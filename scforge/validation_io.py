"""Where the Technical Validation scripts (``validation/``) find their inputs and put their outputs.

Every input comes from an environment variable, or the command-line option that overrides it:

=========================  ====================  ==================================================================
variable                   option                what it names
=========================  ====================  ==================================================================
``HNSCOPE_RELEASE_DIR``    ``--atlas``           the deposited release root as downloaded: the directory that directly holds
                                                 ``metadata/`` and ``atlas/``; the atlas is
                                                 ``$HNSCOPE_RELEASE_DIR/atlas/final_atlas.h5ad``
``HNSCOPE_METADATA_DIR``   ``--meta-dir``        the release metadata tables (default: ``$HNSCOPE_RELEASE_DIR/metadata``)
``HNSCOPE_INPUTS_DIR``     (per script)          hosted inputs that are not in the release (see docs/validation.md)
``HNSCOPE_OUT_DIR``        ``--out-dir``         everything is written under ``<out>/validation/``
=========================  ====================  ==================================================================

A missing variable raises :class:`MissingInput`, which names the variable and the README section to read.  The small
HDF5 readers the scripts share are here too, so that there is one copy of each. The metadata tables are located and
checked by :mod:`scforge.release_tables` (one definition of the release layout); this module only adds the error that
points to the README.
"""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from scforge import release_tables as rt

README_SECTION = "Data access"
RELEASE_VAR = "HNSCOPE_RELEASE_DIR"
INPUTS_VAR = "HNSCOPE_INPUTS_DIR"
OUT_VAR = "HNSCOPE_OUT_DIR"
METADATA_VAR = rt.ENV_VAR
ATLAS_REL = Path("atlas") / "final_atlas.h5ad"
MASTER_NAME = "metadata_master_full.tsv"


class MissingInput(RuntimeError):
    """A required input (variable, option or file) is not available."""


def _readme(var: str) -> str:
    return f"see README.md, section '{README_SECTION}', for {var}"


def _env(name: str, environ=None) -> str:
    value = ((os.environ if environ is None else environ).get(name) or "").strip()
    return value


def env_dir(name: str, environ=None) -> Path:
    """The directory named by the environment variable ``name``; :class:`MissingInput` when unset or blank."""
    value = _env(name, environ)
    if not value:
        raise MissingInput(f"environment variable {name} is not set ({_readme(name)})")
    return Path(value)


def out_dir(override=None, environ=None) -> Path:
    """``--out-dir`` if given, else ``$HNSCOPE_OUT_DIR``."""
    if override and str(override).strip():
        return Path(override)
    return env_dir(OUT_VAR, environ)


def validation_dirs(out) -> tuple[Path, Path]:
    """``(<out>/validation/stats, <out>/validation/figures)``, created."""
    base = Path(out) / "validation"
    stats, figs = base / "stats", base / "figures"
    stats.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    return stats, figs


def atlas_path(override=None, environ=None) -> Path:
    """``--atlas`` if given, else ``$HNSCOPE_RELEASE_DIR/atlas/final_atlas.h5ad`` (the release root holds it directly)."""
    if override and str(override).strip():
        return Path(override)
    if not _env(RELEASE_VAR, environ):
        raise MissingInput(f"no atlas: pass --atlas or set {RELEASE_VAR} to the deposited release root, which holds "
                           f"{ATLAS_REL.as_posix()} ({_readme(RELEASE_VAR)})")
    path = env_dir(RELEASE_VAR, environ) / ATLAS_REL
    if not path.is_file():
        raise MissingInput(f"{path} not found: {RELEASE_VAR} must be the deposited release root, the directory that directly holds "
                           f"{ATLAS_REL.parts[0]}/ and metadata/ ({_readme(RELEASE_VAR)})")
    return path


def master_dir(override=None, environ=None) -> Path:
    """The directory of the metadata tables, as :func:`scforge.release_tables.metadata_dir` decides it: ``--meta-dir``,
    else ``$HNSCOPE_METADATA_DIR``, else ``$HNSCOPE_RELEASE_DIR/metadata``."""
    try:
        return rt.metadata_dir(override, environ)
    except rt.MetadataTablesError as e:
        raise MissingInput(f"{e} (README.md, section '{README_SECTION}')") from None


def input_file(relpath: str, environ=None) -> Path:
    """A hosted input: ``$HNSCOPE_INPUTS_DIR/<relpath>``, which must exist."""
    path = env_dir(INPUTS_VAR, environ) / relpath
    if not path.exists():
        raise MissingInput(f"hosted input {relpath} not found at {path}; fetch it as described in docs/validation.md "
                           f"({_readme(INPUTS_VAR)})")
    return path


def load_master(directory=None, environ=None) -> tuple[pd.DataFrame, Path]:
    """``(table, path)`` of ``metadata_master_full.tsv`` of the release.

    The scripts score against the author-reported labels of the release tables. The directory is checked by
    :func:`scforge.release_tables.assert_tables` (the tables and the columns the scripts read) before anything is read or
    written; a directory that fails is refused.
    """
    d = master_dir(directory, environ)
    try:
        rt.assert_tables(d)
    except rt.MetadataTablesError as e:
        raise SystemExit(f"{e}\n(README.md, section '{README_SECTION}')") from None
    path = d / MASTER_NAME
    return pd.read_csv(path, sep="\t", dtype=str), path


def add_io_args(ap, metadata: bool = False, atlas: bool = True) -> None:
    """``--atlas`` / ``--out-dir`` (and ``--meta-dir`` when ``metadata``); all default to the environment."""
    if atlas:
        ap.add_argument("--atlas", default=None, help="final_atlas.h5ad (default: the deposited atlas under $HNSCOPE_RELEASE_DIR)")
    ap.add_argument("--out-dir", default=None, help="output root; writes <out>/validation/{stats,figures} (default: $HNSCOPE_OUT_DIR)")
    if metadata:
        ap.add_argument("--meta-dir", default=None,
                        help="directory of the metadata tables (default: $HNSCOPE_METADATA_DIR, else $HNSCOPE_RELEASE_DIR/metadata)")


# ---------------------------------------------------------------------------------------------- HDF5 readers
def _text(a) -> np.ndarray:
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a])


def read_obs_col(f: h5py.File, name: str) -> np.ndarray:
    """An obs column of an h5ad as an array: a categorical becomes strings (a missing code is ``"NA"``), text is decoded,
    numbers stay numbers."""
    g = f["obs"][name]
    if isinstance(g, h5py.Group):
        cats = _text(g["categories"][:])
        codes = g["codes"][:]
        return np.where(codes >= 0, cats[np.clip(codes, 0, len(cats) - 1)], "NA")
    a = g[:]
    return _text(a) if a.dtype.kind in ("S", "O", "U") else a


def _index_values(group: h5py.Group) -> np.ndarray:
    key = group.attrs.get("_index", "_index")
    if isinstance(key, bytes):
        key = key.decode()
    return _text(group[key][:])


def obs_index(f: h5py.File) -> np.ndarray:
    """The cell names (obs index)."""
    return _index_values(f["obs"])


def var_index(f: h5py.File) -> np.ndarray:
    """The gene names (var index)."""
    return _index_values(f["var"])


def load_csr_rows(f: h5py.File, rows, n_cols: int) -> sp.csr_matrix:
    """``X[rows, :]`` of the CSR matrix ``X`` of an h5ad, read row by row (the whole matrix is never loaded)."""
    xg = f["X"]
    rows = np.asarray(rows, dtype=np.int64)
    indptr = xg["indptr"][:]
    data_ds, ind_ds = xg["data"], xg["indices"]
    data_parts, ind_parts, lens = [], [], []
    for r in rows:
        a, b = int(indptr[r]), int(indptr[r + 1])
        lens.append(b - a)
        if b > a:
            data_parts.append(data_ds[a:b])
            ind_parts.append(ind_ds[a:b])
    new_ptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    data = np.concatenate(data_parts) if data_parts else np.zeros(0, dtype=np.float32)
    ind = np.concatenate(ind_parts) if ind_parts else np.zeros(0, dtype=np.int64)
    return sp.csr_matrix((data, ind, new_ptr), shape=(len(rows), n_cols))
