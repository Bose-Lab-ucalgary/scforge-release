#!/usr/bin/env python3
"""Inventory of Cell Ranger outputs: merge cohorts into one release tree, or write a manifest.

Two sub-commands share the same manifest format (`sample_id`, `origin`, `path`):

``merge``
    Given one or more cohort `cellranger/` directories in *priority order*, create a
    single release tree (`<release-dir>/cellranger/<sample_id>`) of relative symlinks
    pointing at the real Cell Ranger output of every sample. The first source that
    provides a sample wins (later duplicates are ignored); each link is resolved to the
    *real* directory, so the tree is one flat layer of indirection even when a source
    itself holds symlinks. Writes `<release-dir>/manifest.tsv` with each sample's origin
    cohort and real path. Non-destructive: it never writes into a source cohort and never
    overwrites an existing entry in the release tree.

``manifest``
    Used by workflows/upstream.nf at the end of a run: writes `manifest.tsv` for the
    samples that finished, with the path of each output relative to the output directory
    (`cellranger/<sample_id>`), so the file stays valid when the directory is moved.

Origin of a sample: the label given as `--source LABEL=PATH` / `--origin LABEL`; without
a label, the directory component after the first `results` segment of the real path
(`.../results/<cohort>/results/cellranger/<sid>`), or `external`.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

MANIFEST_COLUMNS = ["sample_id", "origin", "path"]


def derive_cohort(real_path: Path) -> str:
    """Return the cohort directory name from a real Cell Ranger output path.

    Paths look like `.../results/<cohort>/results/cellranger/<sid>`; the cohort
    is the path component immediately after the first `results` segment.
    """
    parts = real_path.parts
    if "results" in parts:
        i = parts.index("results")
        if i + 1 < len(parts):
            return parts[i + 1]
    return "external"


def resolve_sources(sources: list[Path]) -> dict[str, Path]:
    """Map sample_id -> real output dir, first-source-wins across `sources`.

    `sources` are cohort `cellranger/` dirs in descending priority. Entries
    that are symlinks are followed and recorded as their realpath, so the
    result always points at real directories.
    """
    resolved: dict[str, Path] = {}
    for src in sources:
        if not src.is_dir():
            print(f"SKIP source (not a dir): {src}", file=sys.stderr)
            continue
        for entry in sorted(src.iterdir()):
            if not entry.is_dir():  # follows symlinks; non-dir entries ignored
                continue
            sid = entry.name
            if sid in resolved:  # earlier (higher-priority) source already won
                continue
            resolved[sid] = entry.resolve()
    return resolved


def link_release(dest_dir: Path, resolved: dict[str, Path],
                 dry_run: bool) -> tuple[int, int]:
    """Create relative symlinks `dest_dir/<sid>` -> real dir. Returns (linked, skipped)."""
    if not dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)
    linked = skipped = 0
    for sid, real in resolved.items():
        dst = dest_dir / sid
        if dst.exists() or dst.is_symlink():
            skipped += 1
            continue
        if not dry_run:
            rel = os.path.relpath(real, dest_dir)
            dst.symlink_to(rel, target_is_directory=True)
        linked += 1
    return linked, skipped


def write_manifest(out_path: Path, resolved: dict[str, Path], dry_run: bool,
                   origins: dict[str, str] | None = None) -> None:
    """Write sample_id / origin / path for every resolved sample."""
    if dry_run:
        print(f"would write manifest with {len(resolved)} rows to {out_path}")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(MANIFEST_COLUMNS)
        for sid in sorted(resolved):
            real = resolved[sid]
            origin = (origins or {}).get(sid) or derive_cohort(real)
            w.writerow([sid, origin, str(real)])


def write_run_manifest(out_path: Path, sample_ids: list[str], origin: str,
                       prefix: str = "cellranger") -> int:
    """Manifest of one run: path is `<prefix>/<sample_id>`, relative to the output directory."""
    ids = sorted({s.strip() for s in sample_ids if s.strip()})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(MANIFEST_COLUMNS)
        for sid in ids:
            w.writerow([sid, origin, f"{prefix}/{sid}"])
    return len(ids)


def _parse_source(spec: str) -> tuple[str | None, Path]:
    label, sep, path = spec.partition("=")
    if sep and label and "/" not in label:
        return label, Path(path)
    return None, Path(spec)


def _cmd_merge(args: argparse.Namespace) -> int:
    labelled = [_parse_source(s) for s in args.source]
    sources = [p for _, p in labelled]
    resolved = resolve_sources(sources)
    # Origin label of each sample = label of the (first) source that provided it.
    origins: dict[str, str] = {}
    for label, src in reversed(labelled):
        if label and src.is_dir():
            for entry in src.iterdir():
                if entry.is_dir():
                    origins[entry.name] = label
    cr_dir = args.release_dir / "cellranger"
    linked, skipped = link_release(cr_dir, resolved, args.dry_run)
    print(f"samples={len(resolved)} linked={linked} skipped_existing={skipped}")
    write_manifest(args.release_dir / "manifest.tsv", resolved, args.dry_run, origins)
    from collections import Counter
    by_cohort = Counter(origins.get(s) or derive_cohort(p) for s, p in resolved.items())
    for cohort, n in sorted(by_cohort.items()):
        print(f"  {cohort}: {n}")
    return 0


def _cmd_manifest(args: argparse.Namespace) -> int:
    ids = [l for l in args.ids_file.read_text().splitlines()] if args.ids_file else []
    n = write_run_manifest(args.out, ids, args.origin, args.prefix)
    print(f"manifest: {n} samples -> {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("merge", help="merge cohort cellranger/ directories into one release tree")
    m.add_argument("--release-dir", required=True, type=Path,
                   help="cellranger/ and manifest.tsv land here")
    m.add_argument("--source", action="append", required=True,
                   help="repeatable, in priority order: [LABEL=]PATH of a cohort's cellranger/ directory")
    m.add_argument("--dry-run", action="store_true")
    m.set_defaults(func=_cmd_merge)

    k = sub.add_parser("manifest", help="write the manifest of one finished run")
    k.add_argument("--ids-file", required=True, type=Path, help="one sample_id per line")
    k.add_argument("--origin", default="upstream", help="origin label written for every sample")
    k.add_argument("--prefix", default="cellranger", help="directory (relative to the output dir) holding <sample_id>/")
    k.add_argument("--out", required=True, type=Path)
    k.set_defaults(func=_cmd_manifest)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
