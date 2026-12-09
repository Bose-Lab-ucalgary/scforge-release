#!/usr/bin/env python3
"""Prepare a single HPV type for the hybrid reference from a PaVE GFF3.

PaVE ``HPVxxREF.gff`` files embed their genomic sequence (a ``##FASTA`` section)
right alongside the feature table. Extracting *both* from the same file keeps the
annotation coordinates on the sequence they describe.

For one type this emits:
  * ``<contig>.fa``  — FASTA with the contig renamed (e.g. ``chrHPV16``)
  * ``<contig>.gtf`` — Cell Ranger-ready GTF with every ORF kept as a distinct
    gene (gene/transcript/exon/CDS), a namespaced ``gene_id`` (no ``*``/``^``),
    a human-readable ``gene_name`` (``E6*`` preserved), and ``gene_biotype``.

Spliced products (``E6*``, ``E1^E4``, ``E8^E2``) appear in PaVE as repeated
gene/CDS records sharing one ID; they are reassembled into one multi-exon gene.
"""
from __future__ import annotations

import argparse
import dataclasses
import pathlib
import re
import sys
from typing import Dict, List, Tuple
from urllib.parse import unquote

# Feature types in a PaVE GFF that are NOT protein-coding ORFs.
_NON_GENE = {"region", "binding_site", "regulatory_region"}


@dataclasses.dataclass
class Feature:
    seqid: str
    source: str
    feature: str
    start: int
    end: int
    score: str
    strand: str
    phase: str
    attrs: Dict[str, str]


@dataclasses.dataclass
class Parsed:
    seqid: str
    length: int
    features: List[Feature]
    sequence: str


@dataclasses.dataclass
class GeneModel:
    name: str
    strand: str
    # each segment is (start, end, phase) in 1-based inclusive GFF coords
    segments: List[Tuple[int, int, str]]

    @property
    def span(self) -> Tuple[int, int]:
        return (min(s for s, _, _ in self.segments), max(e for _, e, _ in self.segments))


def _parse_attrs(field: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    for entry in field.strip().strip(";").split(";"):
        entry = entry.strip()
        if not entry or "=" not in entry:
            continue
        key, value = entry.split("=", 1)
        attrs[key.strip()] = unquote(value.strip())
    return attrs


def parse_pave_gff(text: str) -> Parsed:
    """Parse a PaVE GFF3 string into features + the embedded genome sequence."""
    feature_part, _, fasta_part = text.partition("##FASTA")

    seqid = ""
    length = 0
    features: List[Feature] = []
    for line in feature_part.splitlines():
        if line.startswith("##sequence-region"):
            toks = line.split()
            if len(toks) >= 4:
                seqid = toks[1]
                length = int(toks[3])
            continue
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 9:
            continue
        features.append(
            Feature(
                seqid=cols[0],
                source=cols[1],
                feature=cols[2],
                start=int(cols[3]),
                end=int(cols[4]),
                score=cols[5],
                strand=cols[6],
                phase=cols[7],
                attrs=_parse_attrs(cols[8]),
            )
        )

    seq_lines = [l.strip() for l in fasta_part.splitlines() if l and not l.startswith(">")]
    sequence = "".join(seq_lines).upper()
    if not seqid and features:
        seqid = features[0].seqid
    return Parsed(seqid=seqid, length=length or len(sequence), features=features, sequence=sequence)


def build_gene_models(parsed: Parsed) -> List[GeneModel]:
    """Reassemble ORF genes (one per distinct gene ID) with their CDS segments."""
    name_by_id: Dict[str, str] = {}
    for f in parsed.features:
        if f.feature == "gene":
            gid = f.attrs.get("ID", "")
            name_by_id[gid] = f.attrs.get("Name", gid)

    segments: Dict[str, List[Tuple[int, int, str]]] = {}
    strand_by_id: Dict[str, str] = {}
    order: List[str] = []
    for f in parsed.features:
        if f.feature != "CDS":
            continue
        parent = f.attrs.get("Parent", "").split(",")[0]
        if not parent:
            continue
        if parent not in segments:
            segments[parent] = []
            order.append(parent)
        segments[parent].append((f.start, f.end, f.phase))
        strand_by_id[parent] = f.strand

    models: List[GeneModel] = []
    for gid in order:
        name = name_by_id.get(gid, gid)
        segs = sorted(segments[gid], key=lambda s: s[0])
        models.append(GeneModel(name=name, strand=strand_by_id.get(gid, "+"), segments=segs))
    models.sort(key=lambda m: m.span[0])
    return models


def safe_gene_id(hpv_type: str, name: str) -> str:
    """Namespaced, parser-safe gene_id: strip ``*``/``^`` and other specials."""
    cleaned = name.replace("*", "star").replace("^", "_")
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", cleaned)
    return f"{hpv_type}_{cleaned}"


def _attr_str(pairs: List[Tuple[str, str]]) -> str:
    return " ".join(f'{k} "{v}";' for k, v in pairs)


def to_gtf(models: List[GeneModel], contig: str, hpv_type: str,
           biotype: str = "protein_coding", source: str = "PaVE") -> str:
    lines: List[str] = []
    for m in models:
        gid = safe_gene_id(hpv_type, m.name)
        tid = f"{gid}-1"
        gstart, gend = m.span
        # Emit BOTH gene_type (GENCODE convention, matches the 10x human base)
        # and gene_biotype (Ensembl convention) so the merged GTF is uniform and
        # works with either downstream tooling.
        base = [("gene_id", gid), ("gene_name", m.name),
                ("gene_type", biotype), ("gene_biotype", biotype)]
        tx = [("gene_id", gid), ("transcript_id", tid), ("gene_name", m.name),
              ("gene_type", biotype), ("gene_biotype", biotype)]

        lines.append("\t".join([contig, source, "gene", str(gstart), str(gend),
                                 ".", m.strand, ".", _attr_str(base)]))
        lines.append("\t".join([contig, source, "transcript", str(gstart), str(gend),
                                 ".", m.strand, ".", _attr_str(tx)]))
        for i, (s, e, phase) in enumerate(m.segments, start=1):
            exon = tx + [("exon_number", str(i))]
            lines.append("\t".join([contig, source, "exon", str(s), str(e),
                                     ".", m.strand, ".", _attr_str(exon)]))
            cds_phase = phase if phase in {"0", "1", "2"} else "0"
            lines.append("\t".join([contig, source, "CDS", str(s), str(e),
                                     ".", m.strand, cds_phase, _attr_str(exon)]))
    return "\n".join(lines) + "\n"


def to_fasta(sequence: str, contig: str, width: int = 60) -> str:
    seq = sequence.upper()
    body = "\n".join(seq[i:i + width] for i in range(0, len(seq), width))
    return f">{contig}\n{body}\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gff", required=True, help="PaVE HPVxxREF.gff (with embedded ##FASTA)")
    ap.add_argument("--type", required=True, help="HPV type label, e.g. HPV16")
    ap.add_argument("--contig", required=True, help="Output contig name, e.g. chrHPV16")
    ap.add_argument("--out-fasta", required=True)
    ap.add_argument("--out-gtf", required=True)
    ap.add_argument("--biotype", default="protein_coding")
    args = ap.parse_args()

    gff_path = pathlib.Path(args.gff)
    if not gff_path.exists():
        ap.error(f"GFF not found: {gff_path}")

    parsed = parse_pave_gff(gff_path.read_text())
    if not parsed.sequence:
        ap.error(f"No embedded ##FASTA sequence found in {gff_path}")
    models = build_gene_models(parsed)
    if not models:
        ap.error(f"No ORF genes parsed from {gff_path}")

    pathlib.Path(args.out_fasta).write_text(to_fasta(parsed.sequence, args.contig))
    pathlib.Path(args.out_gtf).write_text(to_gtf(models, args.contig, args.type, args.biotype))
    return 0


if __name__ == "__main__":
    sys.exit(main())
