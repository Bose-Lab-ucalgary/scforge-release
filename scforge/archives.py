"""Read tar archives (plain, gzip, xz or bzip2) of the release record without unpacking everything.

The release record stores some directories as tar archives. The figure and validation code needs a part of them
(per-sample viral tables, per-stage statistics); :func:`extract` unpacks just the wanted members into a directory, once.

* a member that would land outside the target directory is refused;
* extraction goes to a temporary directory next to the target and is renamed into place, so an interrupted run leaves
  no half-filled target behind;
* nothing here writes next to an archive.
"""
from __future__ import annotations

import os
import shutil
import tarfile
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable

TAR_SUFFIXES = (".tar", ".tar.gz", ".tgz", ".tar.xz", ".tar.bz2")


def find_archives(directory: Path, stem: str) -> list[Path]:
    """Archives ``<stem>.tar``, ``<stem>.tar.gz``, ``<stem>.tar.xz`` ... in ``directory`` (sorted)."""
    directory = Path(directory)
    return sorted(p for sfx in TAR_SUFFIXES for p in [directory / f"{stem}{sfx}"] if p.is_file())


def _safe(name: str, target: Path) -> bool:
    rel = PurePosixPath(name)
    return not rel.is_absolute() and ".." not in rel.parts and (target / name).resolve().is_relative_to(target.resolve())


def _extract_one(archive, tmp, select, flatten, strip, target):
    n = 0
    try:
        tf = tarfile.open(archive, "r:*")
    except tarfile.TarError as e:
        raise SystemExit(f"cannot read {archive}: {e} (tar, tar.gz, tar.xz and tar.bz2 are supported)") from None
    with tf:
        for m in tf:
            if not m.isfile() or (select is not None and not select(m.name)):
                continue
            if not _safe(m.name, tmp):
                raise SystemExit(f"{archive}: member {m.name!r} would leave {target}")
            parts = PurePosixPath(m.name).parts[strip:]
            if not parts:
                continue
            dest = tmp / (parts[-1] if flatten else str(PurePosixPath(*parts)))
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as out:
                shutil.copyfileobj(tf.extractfile(m), out, 1 << 20)
            n += 1
    return n


def extract(archives: Iterable[Path], target: Path, select: Callable[[str], bool] | None = None, flatten: bool = False,
            strip: int = 0, workers: int = 1) -> Path:
    """Unpack the members of ``archives`` for which ``select(name)`` is true into ``target``; return ``target``.

    ``flatten`` writes each selected file under its base name (the directory part of the member is dropped); ``strip`` drops that many
    leading path components of every member name (an archive of ``01_qc/...`` unpacked into ``.../01_qc`` uses ``strip=1``);
    ``workers`` reads that many archives at the same time. A ``target`` that already holds the marker file ``.extracted`` is
    returned unchanged.
    """
    target = Path(target)
    marker = target / ".extracted"
    if marker.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.part-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        archives = list(archives)
        if workers > 1 and len(archives) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(workers, len(archives))) as ex:
                n = sum(ex.map(lambda a: _extract_one(a, tmp, select, flatten, strip, target), archives))
        else:
            n = sum(_extract_one(a, tmp, select, flatten, strip, target) for a in archives)
        (tmp / ".extracted").write_text(f"{n} files\n")
        if target.exists():
            shutil.rmtree(target)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    return target
