#!/usr/bin/env python
"""Download the hosted inputs listed in assets/hosted_inputs.tsv, checking every file against its sha256.

    python scripts/fetch_inputs.py --dest $HNSCOPE_INPUTS_DIR                 # everything
    python scripts/fetch_inputs.py --dest $HNSCOPE_INPUTS_DIR --only figures  # what the figures need
    python scripts/fetch_inputs.py --list [--only validation]                 # names, sizes, groups; downloads nothing

The table has the columns ``name, relpath, size_bytes, sha256, url, needed_by``. ``relpath`` is where the file lands under
``--dest``; ``needed_by`` is a comma-separated list of tags (a group such as ``figures``, ``validation``, ``release`` or
``downstream``, and the script that reads the file). ``--only`` takes one tag. A file is streamed to a temporary file
inside ``--dest``, its size and sha256 are checked, and only then is it moved to its final path; a file that fails
the check never appears there; an existing copy that fails the check is replaced only when the new download has passed (it is
not deleted first). A file already present with the right sha256 is not downloaded again. An archive (``.tar``) is unpacked
next to itself after it has been verified, unless what it holds is already there. Temporary files of an interrupted run
(``.part-*`` in ``--dest``) are removed at the start.

URLs are http(s):// or file://. A row whose URL is still ``<to be filled>`` stops the run before anything is downloaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TABLE = REPO_ROOT / "assets" / "hosted_inputs.tsv"
COLUMNS = ("name", "relpath", "size_bytes", "sha256", "url", "needed_by")
PLACEHOLDER = "<to be filled>"
CHUNK = 1 << 20


def read_table(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise SystemExit(f"{path}: expected the columns {', '.join(COLUMNS)}, found {reader.fieldnames}")
        rows = list(reader)
    for r in rows:
        r["tags"] = {t.strip() for t in r["needed_by"].split(",") if t.strip()}
    return rows


def select(rows: list[dict], only: str | None) -> list[dict]:
    if not only:
        return rows
    chosen = [r for r in rows if only in r["tags"]]
    if not chosen:
        tags = sorted({t for r in rows for t in r["tags"]})
        raise SystemExit(f"--only {only}: no input is needed by '{only}' (tags: {', '.join(tags)})")
    return chosen


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def target_path(dest: Path, row: dict) -> Path:
    rel = PurePosixPath(row["relpath"])
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise SystemExit(f"{row['name']}: relpath {row['relpath']!r} must be relative and stay inside --dest")
    return dest.joinpath(*rel.parts)


def human(n: int) -> str:
    size = float(n)
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{n} B"


def download(row: dict, final: Path, dest: Path) -> None:
    """Stream the URL to a temporary file in ``dest``, verify it, move it to ``final``."""
    name, expected, size = row["name"], row["sha256"].lower(), int(row["size_bytes"])
    tmp = dest / f".part-{os.getpid()}-{final.name}"
    h = hashlib.sha256()
    got = 0
    try:
        with urllib.request.urlopen(row["url"], timeout=120) as resp, open(tmp, "wb") as out:
            for block in iter(lambda: resp.read(CHUNK), b""):
                out.write(block)
                h.update(block)
                got += len(block)
        if got != size:
            raise SystemExit(f"{name}: size {got} bytes downloaded from {row['url']}, expected {size}")
        if h.hexdigest() != expected:
            raise SystemExit(f"{name}: checksum mismatch for {row['relpath']}\n  expected sha256 {expected}\n  got      sha256 {h.hexdigest()}"
                             f"\n  (url {row['url']}); nothing was written to {final}")
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, final)
    except OSError as e:
        raise SystemExit(f"{name}: cannot download {row['url']}: {e}") from None
    finally:
        if tmp.exists():
            tmp.unlink()


def unpack(row: dict, archive: Path, dest: Path, only_if_missing: bool = False) -> None:
    """Unpack a verified ``.tar`` next to itself; a member that would land outside that directory is refused.

    With ``only_if_missing`` nothing is extracted when every member is already there (a verified archive that was unpacked before).
    """
    target = archive.parent.resolve()
    try:
        with tarfile.open(archive) as tf:
            members = tf.getmembers()
            for m in members:
                if not (target / m.name).resolve().is_relative_to(target):
                    raise SystemExit(f"{row['name']}: archive member {m.name!r} would leave {target}")
            if only_if_missing and all((target / m.name).exists() for m in members):
                return
            tf.extractall(target, filter="data")
    except tarfile.TarError as e:
        raise SystemExit(f"{row['name']}: cannot unpack {archive}: {e}") from None


def fetch(rows: list[dict], dest: Path, unpack_archives: bool = True) -> None:
    missing = [r["name"] for r in rows if r["url"].strip() in ("", PLACEHOLDER)]
    if missing:
        raise SystemExit("no download URL yet for: " + "; ".join(missing)
                         + "\n(the URL column of assets/hosted_inputs.tsv is filled in when the files are deposited)")
    dest.mkdir(parents=True, exist_ok=True)
    for stale in dest.glob(".part-*"):
        if stale.is_file():
            stale.unlink()                          # left by an interrupted run
    for r in rows:
        final = target_path(dest, r)
        if final.is_dir():
            raise SystemExit(f"{r['name']}: {final} is a directory, a file is expected there; move it away and run again")
        present = final.is_file() and final.stat().st_size == int(r["size_bytes"]) and sha256_of(final) == r["sha256"].lower()
        if present:
            print(f"present  {r['name']}  ({r['relpath']})")
        else:
            print(f"fetching {r['name']}  ({human(int(r['size_bytes']))}) -> {r['relpath']}", flush=True)
            download(r, final, dest)
            print(f"verified {r['name']}  sha256 {r['sha256'][:12]}")
        if unpack_archives and final.suffix == ".tar":
            unpack(r, final, dest, only_if_missing=present)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", type=Path, help="directory to download into (usually $HNSCOPE_INPUTS_DIR)")
    ap.add_argument("--only", help="fetch only the inputs tagged with this group or script (e.g. figures)")
    ap.add_argument("--table", type=Path, default=DEFAULT_TABLE, help="the inputs table (default assets/hosted_inputs.tsv)")
    ap.add_argument("--list", action="store_true", help="print the inputs (name, size, needed by) and exit")
    ap.add_argument("--no-unpack", action="store_true", help="leave .tar archives packed")
    args = ap.parse_args(argv)
    rows = select(read_table(args.table), args.only)
    if args.list:
        for r in rows:
            print(f"{human(int(r['size_bytes'])):>10}  {r['relpath']:<70}  {r['needed_by']}")
        print(f"{len(rows)} inputs, {human(sum(int(r['size_bytes']) for r in rows))}")
        return
    if args.dest is None:
        ap.error("--dest is required (or use --list)")
    fetch(rows, args.dest, unpack_archives=not args.no_unpack)


if __name__ == "__main__":
    main()
