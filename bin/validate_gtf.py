#!/usr/bin/env python3

"""
Minimal GTF validator producing summary statistics.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys
from typing import Dict


def parse_attributes(field: str) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for entry in field.strip().strip(";").split(";"):
        entry = entry.strip()
        if not entry:
            continue
        if " " not in entry:
            key, value = entry, ""
        else:
            key, value = entry.split(" ", 1)
        value = value.strip().strip('"')
        result[key] = value
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input GTF file")
    parser.add_argument("--output", required=True, help="QC report JSON")
    parser.add_argument("--contig-prefix", required=False, help="Expected contig name/prefix")
    parser.add_argument("--require-biotype", action="store_true",
                        help="Abort if any record lacks gene_biotype (guardrail)")
    parser.add_argument("--require-contigs", default="",
                        help="Comma-separated contigs that MUST appear (guardrail)")
    args = parser.parse_args()

    gtf_path = pathlib.Path(args.input)
    if not gtf_path.exists():
        parser.error(f"GTF not found: {gtf_path}")

    feature_counts = collections.Counter()
    missing_gene_id = 0
    missing_gene_biotype = 0
    missing_transcript_id = 0
    invalid_gene_tokens = 0
    invalid_transcript_tokens = 0
    contig_hits = collections.Counter()
    exon_count = 0
    transcript_required = {
        "transcript",
        "mRNA",
        "exon",
        "CDS",
        "five_prime_UTR",
        "three_prime_UTR",
        "start_codon",
        "stop_codon",
    }

    with gtf_path.open() as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue

            seqname, source, feature, start, end, score, strand, frame, attr_field = parts
            attrs = parse_attributes(attr_field)

            gene_id = attrs.get("gene_id")
            transcript_id = attrs.get("transcript_id")

            if not gene_id:
                missing_gene_id += 1
            elif re.search(r"\s", gene_id):
                invalid_gene_tokens += 1

            # Accept either Ensembl (gene_biotype) or GENCODE (gene_type).
            if "gene_biotype" not in attrs and "gene_type" not in attrs:
                missing_gene_biotype += 1

            if feature in transcript_required and not transcript_id:
                missing_transcript_id += 1
            elif transcript_id and re.search(r"\s", transcript_id):
                invalid_transcript_tokens += 1

            if feature == "exon":
                exon_count += 1

            feature_counts[feature] += 1
            contig_hits[seqname] += 1

    if not feature_counts:
        parser.error("No annotation features parsed from GTF")

    if exon_count == 0:
        parser.error("GTF does not contain exon features; required for spaceranger references")

    if args.contig_prefix and args.contig_prefix not in contig_hits:
        parser.error(
            f"Expected contig '{args.contig_prefix}' not detected; observed contigs: "
            f"{', '.join(sorted(contig_hits))}"
        )

    if args.require_biotype and missing_gene_biotype:
        parser.error(
            f"{missing_gene_biotype} record(s) lack gene_biotype; "
            "every record must carry gene_biotype."
        )

    required = [c.strip() for c in args.require_contigs.split(",") if c.strip()]
    missing_contigs = [c for c in required if c not in contig_hits]
    if missing_contigs:
        parser.error(f"Required contig(s) absent from GTF: {', '.join(missing_contigs)}")

    report = {
        "features": dict(feature_counts),
        "records": int(sum(feature_counts.values())),
        "missing_gene_id": int(missing_gene_id),
        "missing_gene_biotype": int(missing_gene_biotype),
        "missing_transcript_id": int(missing_transcript_id),
        "invalid_gene_tokens": int(invalid_gene_tokens),
        "invalid_transcript_tokens": int(invalid_transcript_tokens),
        "contigs": dict(contig_hits),
        "passed": (
            missing_gene_id == 0
            and missing_transcript_id == 0
            and invalid_gene_tokens == 0
            and invalid_transcript_tokens == 0
            and (missing_gene_biotype == 0 if args.require_biotype else True)
        ),
    }

    pathlib.Path(args.output).write_text(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
