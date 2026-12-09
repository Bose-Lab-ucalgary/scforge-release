"""Locate the per-sample metadata tables of the release.

The release publishes its per-sample tables in ``metadata/``. The figures and the validation scripts read them from there.

* the directory is, in order of precedence, the ``--meta-dir`` argument, the ``HNSCOPE_METADATA_DIR`` environment variable, or
  ``$HNSCOPE_RELEASE_DIR/metadata``. ``HNSCOPE_RELEASE_DIR`` is the release root as downloaded, the directory that directly
  holds ``metadata/`` and ``atlas/``;
* :func:`assert_tables` fails, saying how to fix it, when that directory lacks a table or a column the scripts read.

Nothing here writes anything.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "HNSCOPE_METADATA_DIR"
RELEASE_ENV_VAR = "HNSCOPE_RELEASE_DIR"
#: the per-sample files of metadata/ that the figures and the validation scripts read
TABLES = ("metadata.tsv", "metadata_master_full.tsv", "study_summary.tsv", "hpv_expression_concordance.tsv")
#: columns that the scripts read from metadata.tsv and metadata_master_full.tsv
REQUIRED_COLUMNS = ("donor_id", "chemistry_kit", "library_is_gex", "hpv_status_flag")


class MetadataTablesError(RuntimeError):
    """The directory is not a set of release metadata tables."""


def default_dir(environ=None) -> Path | None:
    """``$HNSCOPE_RELEASE_DIR/metadata``, or None when that variable is not set."""
    environ = os.environ if environ is None else environ
    root = (environ.get(RELEASE_ENV_VAR) or "").strip()
    return Path(root) / "metadata" if root else None


def metadata_dir(override=None, environ=None) -> Path:
    """``override`` (CLI), else ``$HNSCOPE_METADATA_DIR``, else ``$HNSCOPE_RELEASE_DIR/metadata``.  Blank means unset;
    when none is set a :class:`MetadataTablesError` says which to set."""
    environ = os.environ if environ is None else environ
    chosen = (override or "").strip() or (environ.get(ENV_VAR) or "").strip()
    if chosen:
        return Path(chosen)
    fallback = default_dir(environ)
    if fallback is None:
        raise MetadataTablesError(f"no directory of metadata tables: pass --meta-dir or set {ENV_VAR}, or set {RELEASE_ENV_VAR} "
                                  f"to the release root (the tables are then $HNSCOPE_RELEASE_DIR/metadata)")
    return fallback


def table_paths(directory) -> dict:
    """{file name: path} of the per-sample tables in ``directory``."""
    return {name: Path(directory) / name for name in TABLES}


def _header(path: Path) -> list:
    with open(path, encoding="utf-8") as fh:
        return fh.readline().rstrip("\r\n").split("\t")


def assert_tables(directory) -> Path:
    """Return ``directory`` if it holds the tables and columns the scripts read; raise :class:`MetadataTablesError` otherwise."""
    directory = Path(directory)
    how = f"  - set {ENV_VAR} to the directory of the tables, or {RELEASE_ENV_VAR} to the release root (its metadata/ is read)."
    missing = [n for n, p in table_paths(directory).items() if not p.is_file()]      # is_file() follows links: a broken link is missing
    if missing:
        raise MetadataTablesError(f"{directory}: missing {', '.join(missing)}.\n{how}")
    for name in ("metadata.tsv", "metadata_master_full.tsv"):
        lacks = [c for c in REQUIRED_COLUMNS if c not in _header(directory / name)]
        if lacks:
            raise MetadataTablesError(f"{directory / name} has no {', '.join(lacks)} column.\n{how}")
    if "n_donors" not in _header(directory / "study_summary.tsv"):
        raise MetadataTablesError(f"{directory / 'study_summary.tsv'} has no n_donors column.\n{how}")
    return directory
