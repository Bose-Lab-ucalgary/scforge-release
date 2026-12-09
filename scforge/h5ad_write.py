"""In-place writes into an atlas h5ad that never open ``X``, layers or ``var`` for writing.

The finishing step of the atlas (``release/finish_atlas/``) adds two obs columns and replaces the UMAP embeddings of a
44 GB file; going through AnnData would rewrite all of it.  These helpers touch only the obs columns and the obsm
datasets named.  Reading helpers (``read_obs_col``, ``obs_index``) are in :mod:`scforge.validation_io`.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

_ARRAY_ATTRS = {"encoding-type": "array", "encoding-version": "0.2.0"}


def _set_column_order(obs: h5py.Group, name: str) -> None:
    """Put ``name`` last in the column order (idempotent: a previous entry of the same name is removed first)."""
    order = [c.decode() if isinstance(c, bytes) else str(c) for c in obs.attrs["column-order"]]
    order = [c for c in order if c != name] + [name]
    obs.attrs["column-order"] = np.array(order, dtype=object)


def categorical_encoding_version(path: str | Path, default: str = "0.2.0") -> str:
    """The encoding version of the categorical columns the file already has (the file's own, not a constant)."""
    with h5py.File(path, "r") as f:
        for key in f["obs"]:
            g = f["obs"][key]
            if isinstance(g, h5py.Group) and g.attrs.get("encoding-type") == "categorical":
                v = g.attrs.get("encoding-version", default)
                return v.decode() if isinstance(v, bytes) else str(v)
    return default


def append_obs_categorical(path: str | Path, name: str, values) -> None:
    """Write (or replace) the obs column ``name`` as a categorical of the string ``values``."""
    version = categorical_encoding_version(path)
    values = np.asarray(values).astype(str)
    with h5py.File(path, "a") as f:
        obs = f["obs"]
        if len(values) != _n_obs(f):
            raise ValueError(f"{name}: {len(values)} values for {_n_obs(f)} cells")
        if name in obs:
            del obs[name]
        cats, codes = np.unique(values, return_inverse=True)
        g = obs.create_group(name)
        g.attrs["encoding-type"] = "categorical"
        g.attrs["encoding-version"] = version
        g.attrs["ordered"] = False
        c = g.create_dataset("categories", data=np.array(cats, dtype=h5py.string_dtype("utf-8")))
        d = g.create_dataset("codes", data=codes.astype("int32"))
        for ds in (c, d):                                   # anndata warns about arrays written without encoding metadata
            ds.attrs["encoding-type"] = "string-array" if ds is c else "array"
            ds.attrs["encoding-version"] = "0.2.0"
        _set_column_order(obs, name)


def append_obs_bool(path: str | Path, name: str, values) -> None:
    """Write (or replace) the obs column ``name`` as booleans."""
    values = np.asarray(values).astype(bool)
    with h5py.File(path, "a") as f:
        obs = f["obs"]
        if len(values) != _n_obs(f):
            raise ValueError(f"{name}: {len(values)} values for {_n_obs(f)} cells")
        if name in obs:
            del obs[name]
        ds = obs.create_dataset(name, data=values.astype("|b1"))
        for k, v in _ARRAY_ATTRS.items():
            ds.attrs[k] = v
        _set_column_order(obs, name)


def set_obsm(path: str | Path, name: str, array: np.ndarray) -> str:
    """Set ``obsm[name]``.  The same shape and dtype is written into the existing dataset (the HDF5 layout stays as it was,
    which keeps a copy of the file cheap to sync); otherwise the dataset is replaced.  Returns ``"in place"`` or ``"replaced"``
    (``"created"`` when the key was absent)."""
    array = np.asarray(array)
    with h5py.File(path, "a") as f:
        obsm = f["obsm"]
        if array.shape[0] != _n_obs(f):
            raise ValueError(f"obsm[{name}]: {array.shape[0]} rows for {_n_obs(f)} cells")
        if name in obsm:
            ds = obsm[name]
            if isinstance(ds, h5py.Dataset) and ds.shape == array.shape and ds.dtype == array.dtype:
                ds[...] = array
                return "in place"
            del obsm[name]
            mode = "replaced"
        else:
            mode = "created"
        ds = obsm.create_dataset(name, data=array)
        for k, v in _ARRAY_ATTRS.items():
            ds.attrs[k] = v
        return mode


def _n_obs(f: h5py.File) -> int:
    x = f["X"]
    if isinstance(x, h5py.Group):
        return int(tuple(x.attrs["shape"])[0])
    return int(x.shape[0])
