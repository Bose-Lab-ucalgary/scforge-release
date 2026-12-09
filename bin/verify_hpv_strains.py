#!/usr/bin/env python3
"""Independently verify that each chrHPVxx contig in the hybrid reference really
carries the genome of the strain it is labelled with.

Why this exists
---------------
A strain identity that is only a STRING (the gene_id prefix in the reference GTF,
``HPV16_E6`` -> ``HPV16``) trusts whoever built the reference to have put the right
sequence under the right name: a contig labelled with one strain that carries the
genome of another (a wrong accession) would turn every call of that strain into a
false positive and nothing in the pipeline would see it.

This tool checks identity by SEQUENCE, against an INDEPENDENT ground truth
(canonical genomes fetched from NCBI). For each reference contig it computes the
k-mer (k=21) Jaccard similarity to every canonical strain and asserts the best
match is the strain the contig claims to be. Inter-HPV-type divergence is large
(>10%), so the best match is unambiguous; a mislabelled contig (a contig whose closest canonical is
another strain) FAILS loudly.

Pure functions (kmer_jaccard / best_match_strain / verify_contig) are unit-tested
in tests/reference/test_verify_hpv_strains.py. The CLI does the NCBI fetch +
real-reference check.

Usage
-----
    python3 bin/verify_hpv_strains.py \
        --reference-fasta /path/to/GRCh38_HPV/fasta/genome.fa \
        [--types-tsv assets/hpv_types.tsv] \
        [--cache hpv_canonical_refseqs.fasta | --offline-cache hpv_canonical_refseqs.fasta] \
        [--json out.json]

The types table (``--types-tsv``, default ``assets/hpv_types.tsv``; columns
type, contig, pave_id, genbank) is the single source of the type -> contig ->
GenBank accession map; the script holds no accession list of its own.

``--cache`` fetches the canonical genomes from NCBI if the file is absent (or was
written for other accessions) and writes it. ``--offline-cache`` never touches
the network: the canonicals must already be in the given FASTA, one record per
type, header ``>HPV16 <accession>`` with the accession of the types table, and
each of plausible HPV length; otherwise the run aborts.

Exit status is 1 if any contig fails verification, 2 on a usage/input error
(no chrHPV contigs, or a --require-contigs contig is missing).
"""
from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path

# Clusters often sit behind a proxy with a self-signed root CA: Python's bundled
# CAs reject it even though the system (curl) trusts it. Use the system CA bundle
# so we verify against the trust store the host actually uses (never disable
# verification). Honour SSL_CERT_FILE first, then common system bundle paths.
_SYSTEM_CA_CANDIDATES = (
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/ssl/certs/ca-bundle.crt",
)


def _ssl_context() -> ssl.SSLContext:
    cafile = os.environ.get("SSL_CERT_FILE")
    if not cafile:
        cafile = next((p for p in _SYSTEM_CA_CANDIDATES if os.path.exists(p)), None)
    return ssl.create_default_context(cafile=cafile)

# Independent ground truth: the GenBank accession of the PaVE reference genome of
# each type, read from the types table (assets/hpv_types.tsv). The verification
# cross-discriminates among ALL of them, so it is robust even if one accession is a
# non-canonical isolate of the *correct* strain; a wrong-STRAIN contig still fails
# because it matches a different canonical best. The PaVE HPV18 reference differs
# from X05015.1 at 12 nt; that is far below the type-to-type divergence, so the
# best match is still HPV18.
DEFAULT_TYPES_TSV = Path(__file__).resolve().parent.parent / "assets" / "hpv_types.tsv"
REQUIRED_COLUMNS = ("type", "contig", "genbank")

# Approx genome lengths (bp) for a sanity gate on fetched canonicals. HPV genomes
# are ~7.8-7.95 kb; a fetched record far outside this is a bad accession/fetch.
_HPV_LEN_RANGE = (7700, 8050)


# --------------------------------------------------------------------------- #
# Pure functions (unit-tested)
# --------------------------------------------------------------------------- #
def kmer_set(seq: str, k: int = 21) -> set[str]:
    """Set of canonical (strand-collapsed) k-mers of ``seq``.

    Each k-mer is stored as the lexicographically smaller of itself and its
    reverse complement, so orientation of the contig vs the canonical does not
    matter for the comparison.
    """
    seq = seq.upper().replace("\n", "")
    out: set[str] = set()
    if len(seq) < k:
        return out
    comp = str.maketrans("ACGT", "TGCA")
    for i in range(len(seq) - k + 1):
        kmer = seq[i : i + k]
        rc = kmer.translate(comp)[::-1]
        out.add(kmer if kmer <= rc else rc)
    return out


def kmer_jaccard(a: str, b: str, k: int = 21) -> float:
    """Jaccard similarity of the k-mer sets of two sequences (0..1)."""
    sa, sb = kmer_set(a, k), kmer_set(b, k)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


def best_match_strain(
    seq: str, canonical: dict[str, str], k: int = 21
) -> tuple[str, float]:
    """Return (strain, score) of the canonical with the highest k-mer Jaccard."""
    best_strain, best_score = "", -1.0
    for strain, cseq in canonical.items():
        score = kmer_jaccard(seq, cseq, k)
        if score > best_score:
            best_strain, best_score = strain, score
    return best_strain, best_score


def strain_from_contig(name: str) -> str:
    """`chrHPV52` -> `HPV52`; `HPV16` -> `HPV16`."""
    n = name.strip()
    if n.lower().startswith("chr"):
        n = n[3:]
    return n


@dataclass
class VerifyResult:
    contig: str
    label_strain: str
    best_match: str
    best_score: float
    ok: bool
    note: str = ""


def verify_contig(
    contig_name: str,
    contig_seq: str,
    canonical: dict[str, str],
    k: int = 21,
    min_score: float = 0.30,
    label: str | None = None,
) -> VerifyResult:
    """Verify a single contig's labelled strain against the canonicals.

    ``ok`` is True iff the best-matching canonical IS the labelled strain AND the
    match score clears ``min_score`` (guards against a contig that matches nothing
    well, e.g. a truncated or contaminated sequence). ``label`` is the strain the
    types table assigns to the contig; without it the name is parsed (`chrHPV52`).
    """
    label = label or strain_from_contig(contig_name)
    best, score = best_match_strain(contig_seq, canonical, k)
    if label not in canonical:
        return VerifyResult(contig_name, label, best, score, False,
                            f"no canonical for labelled strain {label!r}")
    if best != label:
        return VerifyResult(contig_name, label, best, score, False,
                            f"MISLABEL: labelled {label} but sequence matches {best}")
    if score < min_score:
        return VerifyResult(contig_name, label, best, score, False,
                            f"weak match (score {score:.3f} < {min_score})")
    return VerifyResult(contig_name, label, best, score, True, "ok")


# --------------------------------------------------------------------------- #
# IO (CLI)
# --------------------------------------------------------------------------- #
def load_types(path: Path) -> list[dict[str, str]]:
    """Rows of the types table (tab separated, header type/contig/pave_id/genbank)."""
    if not path.exists():
        raise SystemExit(f"types table not found: {path}")
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    header = lines[0].split("\t")
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise SystemExit(f"{path}: missing column(s) {', '.join(missing)}")
    rows = [dict(zip(header, ln.split("\t"))) for ln in lines[1:]]
    if not rows:
        raise SystemExit(f"{path}: no types listed")
    return rows


def accessions_from_types(rows: list[dict[str, str]]) -> dict[str, str]:
    return {r["type"]: r["genbank"] for r in rows}


def read_fasta(path: Path, prefix: str | None = None, names: set[str] | None = None) -> dict[str, str]:
    """Read a FASTA into {contig_name: sequence}. With ``prefix`` and/or ``names``
    keep only contigs whose name starts with the prefix or is in ``names``."""
    seqs: dict[str, list[str]] = {}
    name = None
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                name = line[1:].strip().split()[0]
                if (prefix is None and names is None) or (prefix and name.startswith(prefix)) \
                        or (names is not None and name in names):
                    seqs[name] = []
                else:
                    name = None
            elif name is not None:
                seqs[name].append(line.strip())
    return {n: "".join(parts) for n, parts in seqs.items()}


def _efetch_fasta(accession: str) -> str:
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=nuccore&id={accession}&rettype=fasta&retmode=text"
    )
    with urllib.request.urlopen(url, timeout=60, context=_ssl_context()) as resp:
        text = resp.read().decode()
    lines = [ln.strip() for ln in text.splitlines() if not ln.startswith(">")]
    return "".join(lines)


def _cache_accessions(path: Path) -> dict[str, str]:
    """{strain: accession} from the `>STRAIN ACCESSION` headers of a cache FASTA."""
    out: dict[str, str] = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                toks = line[1:].split()
                if len(toks) >= 2:
                    out[toks[0]] = toks[1]
    return out


def _check_length(strain: str, acc: str, seq: str) -> None:
    if not (_HPV_LEN_RANGE[0] <= len(seq) <= _HPV_LEN_RANGE[1]):
        raise SystemExit(
            f"canonical {strain} ({acc}) length {len(seq)} outside HPV range "
            f"{_HPV_LEN_RANGE}; bad accession, truncated cache or bad fetch"
        )


def load_canonicals(accessions: dict[str, str], cache: Path | None,
                    offline_cache: Path | None = None) -> dict[str, str]:
    """Load the canonical genomes of ``accessions`` ({strain: GenBank accession}).

    With ``offline_cache``: read them from that FASTA only (no network). It must
    hold every strain, under the header accession of ``accessions``, each of
    plausible HPV length; anything else aborts. Otherwise use ``cache`` if present
    and current, else fetch from NCBI and write ``cache``.
    """
    if offline_cache is not None:
        if not offline_cache.exists():
            raise SystemExit(f"--offline-cache file not found: {offline_cache}")
        cached = read_fasta(offline_cache)
        missing = [s for s in accessions if s not in cached]
        if missing:
            raise SystemExit(
                f"--offline-cache {offline_cache} lacks canonical genome(s): {', '.join(missing)}"
            )
        have = _cache_accessions(offline_cache)
        wrong = [s for s in accessions if have.get(s) != accessions[s]]
        if wrong:
            detail = "; ".join(f"{s}: header {have.get(s)!r}, expected {accessions[s]!r}" for s in wrong)
            raise SystemExit(f"--offline-cache {offline_cache} has the wrong accession ({detail})")
        for s, acc in accessions.items():
            _check_length(s, acc, cached[s])
        return {s: cached[s] for s in accessions}
    if cache and cache.exists():
        cached = read_fasta(cache)
        # A cache written for other accessions (header `>HPV16 <accession>`) is stale.
        if set(cached) >= set(accessions) and _cache_accessions(cache) == accessions:
            return {s: cached[s] for s in accessions}
    seqs: dict[str, str] = {}
    for strain, acc in accessions.items():
        seq = _efetch_fasta(acc)
        _check_length(strain, acc, seq)
        seqs[strain] = seq
        print(f"  fetched {strain} = {acc} ({len(seq)} bp)", file=sys.stderr)
        time.sleep(0.4)  # be polite to NCBI
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "w") as fh:
            for strain, seq in seqs.items():
                fh.write(f">{strain} {accessions[strain]}\n")
                for i in range(0, len(seq), 70):
                    fh.write(seq[i : i + 70] + "\n")
        print(f"  cached canonicals -> {cache}", file=sys.stderr)
    return seqs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference-fasta", required=True, type=Path,
                    help="hybrid reference genome.fa containing chrHPVxx contigs")
    ap.add_argument("--types-tsv", type=Path, default=DEFAULT_TYPES_TSV,
                    help="types table: type, contig, pave_id, genbank (default: assets/hpv_types.tsv)")
    ap.add_argument("--cache", type=Path, default=Path("hpv_canonical_refseqs.fasta"),
                    help="FASTA cache of canonical genomes (fetched from NCBI if absent)")
    ap.add_argument("--offline-cache", type=Path, default=None,
                    help="read the canonical genomes from this FASTA and never use the "
                         "network (abort if any is missing); overrides --cache")
    ap.add_argument("--prefix", default="chrHPV",
                    help="also verify every contig with this name prefix; one that is not "
                         "in the types table fails")
    ap.add_argument("--require-contigs", default="",
                    help="extra comma-separated contig names that MUST be present; all "
                         "contigs of the types table are always required")
    ap.add_argument("--k", type=int, default=21)
    ap.add_argument("--min-score", type=float, default=0.30)
    ap.add_argument("--json", type=Path, help="write results JSON here")
    args = ap.parse_args()

    print("Loading canonical HPV genomes (independent ground truth)...", file=sys.stderr)
    rows = load_types(args.types_tsv)
    accessions = accessions_from_types(rows)
    strain_of = {r["contig"]: r["type"] for r in rows}
    canonical = load_canonicals(accessions, args.cache, offline_cache=args.offline_cache)

    contigs = read_fasta(args.reference_fasta, prefix=args.prefix, names=set(strain_of))
    if not contigs:
        print(f"ERROR: none of the contigs of {args.types_tsv} (or prefix {args.prefix!r}) "
              f"in {args.reference_fasta}", file=sys.stderr)
        return 2

    required = list(strain_of) + [c.strip() for c in args.require_contigs.split(",") if c.strip()]
    absent = [c for c in required if c not in contigs]
    if absent:
        print(f"ERROR: required contig(s) absent from {args.reference_fasta}: {', '.join(absent)}",
              file=sys.stderr)
        return 2

    results = []
    for name, seq in sorted(contigs.items()):
        if name not in strain_of:
            results.append(VerifyResult(name, strain_from_contig(name), "", 0.0, False,
                                        f"contig {name!r} is not in the types table {args.types_tsv.name}"))
        else:
            results.append(verify_contig(name, seq, canonical, k=args.k, min_score=args.min_score,
                                         label=strain_of[name]))

    print(f"\n{'contig':<12} {'label':<7} {'best':<7} {'score':>6}  verdict")
    print("-" * 48)
    n_fail = 0
    for r in results:
        verdict = "PASS" if r.ok else "FAIL"
        if not r.ok:
            n_fail += 1
        print(f"{r.contig:<12} {r.label_strain:<7} {r.best_match:<7} "
              f"{r.best_score:>6.3f}  {verdict}  {r.note if not r.ok else ''}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps([asdict(r) for r in results], indent=2))
        print(f"\nwrote {args.json}", file=sys.stderr)

    if n_fail:
        print(f"\n{n_fail}/{len(results)} contigs FAILED strain verification.", file=sys.stderr)
        return 1
    print(f"\nAll {len(results)} contigs verified: sequence matches label.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
