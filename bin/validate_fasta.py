#!/usr/bin/env python3

"""
Simple FASTA QC: counts sequences and reports length statistics.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input FASTA file")
    parser.add_argument("--output", required=True, help="QC report JSON")
    parser.add_argument(
        "--require-contigs",
        default="",
        help="Comma-separated contig names that MUST be present (guardrail); "
             "the build aborts if any is missing.",
    )
    args = parser.parse_args()

    fasta_path = pathlib.Path(args.input)
    if not fasta_path.exists():
        parser.error(f"FASTA not found: {fasta_path}")

    lengths = []
    current_len = 0
    headers = []

    with fasta_path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_len:
                    lengths.append(current_len)
                    current_len = 0
                headers.append(line[1:].split()[0])
            else:
                current_len += len(line)
        if current_len:
            lengths.append(current_len)

    if not lengths:
        parser.error("No sequences detected in FASTA file")

    duplicates = [name for name, count in collections.Counter(headers).items() if count > 1]
    if duplicates:
        parser.error(f"Duplicate contig names detected in FASTA: {', '.join(sorted(duplicates))}")

    invalid_headers = [h for h in headers if re.search(r"\s", h)]
    if invalid_headers:
        parser.error(f"Contig headers contain whitespace; sanitize: {', '.join(sorted(invalid_headers))}")

    required = [c.strip() for c in args.require_contigs.split(",") if c.strip()]
    missing = [c for c in required if c not in set(headers)]
    if missing:
        parser.error(
            f"Required contig(s) absent from FASTA: {', '.join(missing)}. "
            f"Present: {', '.join(headers[:5])}{'...' if len(headers) > 5 else ''}"
        )

    stats = {
        "sequence_count": len(lengths),
        "total_length": int(sum(lengths)),
        "min_length": int(min(lengths)),
        "max_length": int(max(lengths)),
        "mean_length": float(sum(lengths) / len(lengths)),
        "contigs": headers,
    }

    pathlib.Path(args.output).write_text(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
