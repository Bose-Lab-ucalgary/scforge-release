"""10x cell-barcode whitelist membership + read-role rescue.

Overrides prepare_cellranger.py's *negative* length/entropy verdict with ground
truth: a FASTQ whose first 16bp match a 10x barcode whitelist IS the barcode (R1)
read, regardless of its length (docs/upstream.md, "Barcode whitelist rescue").
"""
from __future__ import annotations
import gzip
import os
from typing import IO, Iterator, Optional

# Full GEX barcode whitelist set by chemistry generation (Cell Ranger 9.x).
# "as-sequenced" (_TRU) variants — matched against raw R1 first-16bp.
# ~11.8M barcodes total → ~0.4 GB resident / ~0.75 GB peak (vs prep's 16 GB budget).
WHITELIST_FILES = {
    "v2":   "737K-august-2016.txt",          # 3' v2 / classic 5' (shared list)
    "v3":   "3M-february-2018_TRU.txt.gz",   # 3' v3
    "v4":   "3M-3pgex-may-2023_TRU.txt.gz",  # 3' v4
    "5pv3": "3M-5pgex-jan-2023.txt.gz",      # 5' v3
}

def _open(path: str) -> IO[str]:
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)

def _const_zero(_path: str) -> float:
    return 0.0

def load_whitelist(path: str) -> set[str]:
    with _open(path) as fh:
        return {ln.strip() for ln in fh if ln.strip()}

def iter_first16(fastq_path: str, n_reads: int) -> Iterator[str]:
    if n_reads <= 0:
        return
    # Handle closes when exhausted or GC'd; callers that early-break on a huge file should wrap in closing().
    with _open(fastq_path) as fh:
        seen = 0
        for li, line in enumerate(fh):
            if li % 4 == 1:
                yield line.strip().upper()[:16]
                seen += 1
                if seen >= n_reads:
                    return

def match_fraction(fastq_path: str, whitelist: set, n_reads: int = 1000,
                   max_scan: Optional[int] = None) -> float:
    """Fraction of *valid* first-16bp barcodes that are in ``whitelist``.

    ``n_reads`` is the target number of VALID barcodes (full-length, no ``N``) to
    evaluate — not the number of reads scanned. Barcodes shorter than 16bp or
    containing ``N`` are skipped entirely (excluded from the denominator): an
    ``N`` barcode can never be a whitelist hit, so counting it would deflate the
    score. To reach valid barcodes past a leading low-quality block (a bad
    starting tile can emit thousands of N-bearing reads), the scanner reads up to ``max_scan`` reads (default
    ``n_reads * 50``) until it has collected ``n_reads`` valid barcodes.
    """
    if max_scan is None:
        max_scan = n_reads * 50
    total = hits = 0
    for bc in iter_first16(fastq_path, max_scan):
        if len(bc) < 16 or "N" in bc:
            continue
        total += 1
        if bc in whitelist:
            hits += 1
        if total >= n_reads:
            break
    return hits / total if total else 0.0

# Exit status of the prepare scripts when whitelist rescue is requested but no whitelist file is
# there (a configuration error, not a property of the sample); workflows/upstream.nf stops the run on it.
EXIT_WHITELIST_MISSING = 78


class WhitelistDirError(RuntimeError):
    """The barcode whitelist directory holds none of the expected whitelist files."""


def require_whitelists(whitelist_dir: str) -> list[str]:
    """Names of the whitelist files found in ``whitelist_dir``; raise WhitelistDirError if none."""
    present = [f for f in WHITELIST_FILES.values() if os.path.exists(os.path.join(whitelist_dir, f))]
    if not present:
        raise WhitelistDirError(
            f"barcode whitelist rescue is on but {whitelist_dir!r} holds none of the 10x whitelist files "
            f"({', '.join(WHITELIST_FILES.values())}). Point --barcode_whitelist_dir (or --cellranger_path) "
            f"at a Cell Ranger installation (<cellranger>/lib/python/cellranger/barcodes), or switch the rescue "
            f"off with --barcode_whitelist_rescue false.")
    return present


def load_whitelists(whitelist_dir: str) -> dict:
    out = {}
    for gen, fname in WHITELIST_FILES.items():
        p = os.path.join(whitelist_dir, fname)
        if os.path.exists(p):
            out[gen] = load_whitelist(p)
    return out

# Default min_match=0.15 sits in the gap between the exact-match fractions of real 10x
# barcode reads and those of non-10x reads; exact matching of raw barcodes reads lower than
# tolerant matching but is cleanly bimodal (docs/upstream.md, "Barcode whitelist rescue").
def rescue_classification(fastq_paths: list[str], whitelists, *, min_match: float = 0.15,
                          n_reads: int = 1000, read_len_fn=None) -> Optional[dict]:
    """Return {'R1','R2','I1','barcode_generation','match_scores'} if any file's
    first-16bp matches a whitelist >= min_match, else None. read_len_fn(path)->float
    gives mean read length (used to assign R2=longest, I1=short <20bp)."""
    if not fastq_paths:
        return None
    if read_len_fn is None:
        if len(fastq_paths) > 1:
            raise ValueError(
                "read_len_fn is required to assign R2/I1 for multi-file samples")
        read_len_fn = _const_zero
    scores = {}
    for p in fastq_paths:
        best_gen, best_frac = None, 0.0
        for gen, wl in whitelists.items():
            f = match_fraction(p, wl, n_reads)
            if f > best_frac:
                best_gen, best_frac = gen, f
        scores[p] = (best_gen, best_frac)
    # On a score tie, max() keeps the first file in fastq_paths order.
    # Real barcode reads score ~1.0 vs cDNA ~0.0, so ties are not expected in practice.
    r1 = max(scores, key=lambda p: scores[p][1])
    if scores[r1][1] < min_match:
        return None
    rest = [p for p in fastq_paths if p != r1]
    i1 = next((p for p in rest if read_len_fn(p) < 20), None)
    cdna = [p for p in rest if p != i1]
    r2 = max(cdna, key=read_len_fn) if cdna else None
    return {
        "R1": r1, "R2": r2, "I1": i1,
        "barcode_generation": scores[r1][0],
        "match_scores": {os.path.basename(p): round(scores[p][1], 3) for p in fastq_paths},
    }
