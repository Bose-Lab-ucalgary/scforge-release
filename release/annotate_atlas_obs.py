#!/usr/bin/env python3
"""Add sample-level annotation columns from the metadata table to the ``obs`` of the atlas ``.h5ad``.

The atlas the downstream workflow writes (``final_atlas.h5ad``) carries the per-sample columns of the sample table it was given in
every cell's obs.  ``metadata_master_full.tsv`` (the master) holds the per-sample columns of the release.  This tool

  1. copies the atlas to a NEW file (never in place; the source is only read),
  2. writes the master's per-sample columns into the obs of the copy (existing columns are updated where the value differs,
     missing columns are added),
  3. verifies that nothing else in the file changed.

``X``, every layer, ``raw``, ``obsm``, ``var``, ``varm``, ``uns`` and every other obs column are not loaded as matrices and are
not rewritten; their stored bytes stay where the copy put them.

Column mapping
--------------
* The key is ``sample_id`` (SRX/HRX accession; unique in every table; every atlas id is in the master).
* Existing columns = columns present in BOTH the obs and the master (the atlas obs was built by joining the sample table onto
  cells by sample_id, so the names are identical).  Each is per-sample constant in the obs (a column that varies within a sample
  aborts the run).  A column whose per-sample values already equal the master is left untouched (action ``keep``: no byte
  moves); otherwise it is written from the master (action ``rewrite``) with the dtype of the existing column
  (categorical of strings stays categorical; float64 stays float64; an all-NaN float64 column that the master fills with text
  becomes a categorical).
* New columns = master columns that the obs does not have (donor_id, chemistry_source, chemistry_kit, library_is_gex and the
  derived columns), inserted after their predecessor in the master's column order.
* The columns of ``RELEASE_EXCLUDE`` (``hpv_status_flag``, ``qc_flags``) are not written to the obs; when the source obs has one,
  it is left out of the copy (``--exclude`` sets the list).
* Master columns named in ``--exclude`` and master-only samples (not in the atlas) are ignored.
* Types of the new columns: text -> categorical (blank = missing); the numeric columns -> float64;
  ``library_is_gex`` -> bool when every sample has a value, else categorical.
* ``uns``: a ``<column>_colors`` entry of a written categorical column whose category list changed is removed
  (scanpy regenerates it).

Usage
-----
    annotate_atlas_obs.py plan   --src S --master M
    annotate_atlas_obs.py apply  --src S --dst D --master M
    annotate_atlas_obs.py verify --src S --dst D --master M [--workers 8] [--open-check]
    annotate_atlas_obs.py open-check --src S --dst D --master M   (anndata backed + scanpy only; slow at 44 GB)
    annotate_atlas_obs.py run    (apply + verify)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem, write_elem
from scforge.utils import hdf5_str

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:      # the verify workers (a process pool) import this module by name
    sys.path.insert(0, str(_HERE))

KEY = "sample_id"
OBS = "obs"
#: master columns that this step does not write to the obs (left out of the copy when the source obs has them)
RELEASE_EXCLUDE = ("hpv_status_flag", "qc_flags")
DEFAULT_EXCLUDE = RELEASE_EXCLUDE
#: master columns that are numbers by definition (float64 in the obs when every value parses)
NUMERIC_NEW = frozenset({"age_years", "mean_reads_per_cell_canonical", "median_genes_per_cell_canonical",
                         "valid_barcode_pct_canonical", "sequencing_saturation"})
BOOL_NEW = frozenset({"library_is_gex"})
#: the obs columns that mirror the sample table given to the downstream workflow and stay in the release.  Any other column the
#: master shares with the obs is refused (it would overwrite a column the pipeline computed), and a column on this list that
#: the master lacks is refused (it would stay silently stale).
EXPECTED_MIRROR = frozenset("""
    curated study_accession geo_series biosample patient_id tissue_raw tissue_category primary_site subsite sex
    hpv_status hpv_expression_evidence hpv_candidate_positive t_stage n_stage stage_group smoking_status alcohol_use
    treatment_status organism instrument_model library_strategy chemistry n_runs total_spots ethnicity country
    est_cells n_reads sequencing_saturation hpv_pos_cells
    hpv_total_umis pct_hpv_cells hpv_dominant_type hpv_types hpv_measured_status hpv_concordance
    library_type""".split())
#: the columns this tool adds (a re-plan of a file that already carries them finds them in the obs as well)
EXPECTED_ADDED = frozenset("""
    donor_id chemistry_source chemistry_kit library_is_gex subsite_laterality age_years age_group tnm_prefix
    m_canonical release_date_canonical tissue_class_canonical mean_reads_per_cell_canonical median_genes_per_cell_canonical
    valid_barcode_pct_canonical""".split())
GZIP = {"compression": "gzip"}
BLOCK_BYTES = 64 << 20


class AnnotateError(RuntimeError):
    """The atlas cannot be annotated from this master (or a destination is not allowed)."""


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _h5open(path, mode="r"):
    try:
        return h5py.File(path, mode, locking=False)
    except TypeError:                                   # h5py < 3.5
        return h5py.File(path, mode)


def _parse_floats(strs):
    """Floats for the strings ('' -> NaN) or None when any non-blank value is not a finite number."""
    out = np.full(len(strs), np.nan)
    for i, s in enumerate(strs):
        if s == "":
            continue
        try:
            v = float(s)
        except ValueError:
            return None
        if not np.isfinite(v):
            return None
        out[i] = v
    return out


def _float_str(v) -> str:
    return "" if (v is None or (isinstance(v, float) and np.isnan(v))) else repr(float(v))


def read_master(path) -> pd.DataFrame:
    """The master as strings (blank = ''), indexed by sample_id."""
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, encoding="utf-8")
    if KEY not in df.columns:
        raise AnnotateError(f"{path}: no {KEY} column")
    if (df[KEY] == "").any():
        raise AnnotateError(f"{path}: blank {KEY}")
    dup = sorted(df[KEY][df[KEY].duplicated()].unique())
    if dup:
        raise AnnotateError(f"{path}: duplicate {KEY}: {', '.join(dup[:10])}")
    return df.set_index(KEY, drop=False)


# --------------------------------------------------------------------------- #
# reading obs columns (h5py, one column at a time)
# --------------------------------------------------------------------------- #
def _obs_order(obs):
    return [hdf5_str(c) for c in obs.attrs["column-order"]]


def _load_col(node) -> dict:
    """{kind: cat|float|bool|int|other, ...} of one obs column node."""
    if isinstance(node, h5py.Group):
        if hdf5_str(node.attrs.get("encoding-type", "")) == "categorical":
            return {"kind": "cat", "codes": node["codes"][:], "cats": np.array([hdf5_str(c) for c in node["categories"][:]],
                                                                                dtype=object),
                    "ordered": bool(node.attrs.get("ordered", False))}
        return {"kind": "other", "dtype": "group"}
    if node.shape is None:
        return {"kind": "other", "dtype": "empty"}
    arr = node[:]
    k = arr.dtype.kind
    kind = {"f": "float", "b": "bool", "i": "int", "u": "int"}.get(k, "other")
    return {"kind": kind, "values": arr, "dtype": str(arr.dtype)}


def _dtype_name(col) -> str:
    return "category" if col["kind"] == "cat" else col.get("dtype", col["kind"])


def _per_sample_old(col, sid_codes, n_samples):
    """(values per sample code, boolean mask of samples where the column varies).

    cat -> object array of strings ('' = missing); float -> float64 (NaN = missing); other kinds -> the first value."""
    present = np.bincount(sid_codes, minlength=n_samples) > 0
    if col["kind"] == "cat":
        codes, cats = col["codes"], col["cats"]
        k = len(cats) + 1
        key = sid_codes.astype(np.int64) * k + (codes.astype(np.int64) + 1)
        uk = np.unique(key)
        s_of, c_of = uk // k, uk % k - 1
        varies = np.zeros(n_samples, bool)
        seen = np.bincount(s_of, minlength=n_samples)
        varies[seen > 1] = True
        out = np.full(n_samples, "", dtype=object)
        for s, c in zip(s_of, c_of):
            if not varies[s]:
                out[s] = cats[c] if c >= 0 else ""
        return out, varies
    vals = col["values"]
    df = pd.DataFrame({"s": sid_codes, "v": vals})
    g = df.groupby("s", sort=True)["v"]
    nun = g.nunique(dropna=False).reindex(range(n_samples))
    first = g.first().reindex(range(n_samples))
    varies = (nun.fillna(1).to_numpy() > 1) & present
    out = first.to_numpy()
    return out, varies


@dataclass
class ColPlan:
    name: str
    action: str                                   # keep | rewrite | add
    old_dtype: str | None
    new_dtype: str
    new_strings: np.ndarray                       # master value per sample code ('' = blank)
    n_samples_changed: int = 0
    n_cells_changed: int = 0
    changed: list = field(default_factory=list)   # {sample_id, old, new}
    old_categories: list | None = None
    new_categories: list | None = None

    def summary(self) -> dict:
        d = {"action": self.action, "old_dtype": self.old_dtype, "new_dtype": self.new_dtype,
             "n_samples_changed": self.n_samples_changed, "n_cells_changed": self.n_cells_changed,
             "changed_samples": self.changed}
        if self.new_categories is not None:
            d["n_categories"] = len(self.new_categories)
        return d


@dataclass
class Plan:
    n_cells: int
    sample_ids: list
    cells_per_sample: np.ndarray
    sid_codes: np.ndarray
    cols: dict                                    # name -> ColPlan, in final order of appearance
    final_order: list
    excluded: list
    uns_colors_removed: list
    obs_order: list
    dropped: list = field(default_factory=list)       # obs columns of the source that stay out of the release

    def summary(self) -> dict:
        return {"n_cells": self.n_cells, "n_samples": int((self.cells_per_sample > 0).sum()),
                "n_sample_categories": len(self.sample_ids),
                "mirror_columns": [c for c, p in self.cols.items() if p.action != "add"],
                "new_columns": [c for c, p in self.cols.items() if p.action == "add"],
                "excluded_columns": self.excluded, "final_column_order": self.final_order,
                "uns_colors_removed": self.uns_colors_removed, "dropped_columns": self.dropped,
                "columns": {c: p.summary() for c, p in self.cols.items()}}


def _decide_new(name, old_kind, strs):
    """(kind, array) for the new per-sample strings: kind in cat|float|bool; array = parsed floats / None."""
    if old_kind == "float" or name in NUMERIC_NEW:
        f = _parse_floats(strs)
        if f is not None:
            return "float", f
        return "cat", None
    if name in BOOL_NEW and len(strs) and all(s in ("True", "False") for s in strs):
        return "bool", None
    return "cat", None


def _new_categories(strs, present):
    return sorted({s for s, p in zip(strs, present) if p and s != ""})


def plan_annotation(src, master_path, *, exclude=DEFAULT_EXCLUDE, allow_mirror=()) -> Plan:
    """Compare the obs of ``src`` with the master; reads obs only (never X)."""
    master = read_master(master_path)
    exclude = tuple(exclude)
    with _h5open(src) as f:
        obs = f[OBS]
        order = _obs_order(obs)
        if KEY not in order:
            raise AnnotateError(f"{src}: obs has no {KEY} column")
        sid = _load_col(obs[KEY])
        if sid["kind"] != "cat":
            raise AnnotateError(f"{src}: obs {KEY} is not categorical")
        if (sid["codes"] < 0).any():
            raise AnnotateError(f"{src}: {int((sid['codes'] < 0).sum())} cells have no {KEY}")
        sid_codes = sid["codes"].astype(np.int64)
        sample_ids = [str(c) for c in sid["cats"]]
        n_samples = len(sample_ids)
        cps = np.bincount(sid_codes, minlength=n_samples)
        present = cps > 0
        missing = [s for s, p in zip(sample_ids, present) if p and s not in master.index]
        if missing:
            raise AnnotateError(f"{len(missing)} atlas samples are not in the master: {', '.join(missing[:10])}")
        sub = master.reindex(sample_ids)                  # rows of unused categories become NaN: only used ones are read
        n_cells = int(len(sid_codes))

        dropped = [c for c in order if c in exclude and c != KEY]
        mirror = [c for c in order if c in master.columns and c != KEY and c not in exclude]
        stray = [c for c in mirror if c not in EXPECTED_MIRROR and c not in EXPECTED_ADDED and c not in allow_mirror]
        if stray:
            raise AnnotateError(f"the master has columns that collide with obs columns that are not known metadata "
                             f"mirrors: {', '.join(stray)} (pass --allow-mirror to overwrite them on purpose)")
        absent = [c for c in order if c in EXPECTED_MIRROR and c not in master.columns]
        if absent:
            raise AnnotateError(f"the master lacks columns the atlas obs mirrors: {', '.join(absent)}; "
                             f"they would stay stale")
        new_cols = [c for c in master.columns if c not in order and c != KEY and c not in exclude]
        excluded = [c for c in exclude if c in master.columns]
        cols: dict = {}
        for c in mirror:
            col = _load_col(obs[c])
            strs = np.where(present, sub[c].fillna("").to_numpy(dtype=object), "")
            old_vals, varies = _per_sample_old(col, sid_codes, n_samples)
            if varies.any():
                bad = [sample_ids[i] for i in np.flatnonzero(varies)][:5]
                raise AnnotateError(f"obs column {c!r} varies within sample ({len(np.flatnonzero(varies))} samples, "
                                 f"e.g. {', '.join(bad)}); it is not a per-sample mirror column")
            kind, parsed = _decide_new(c, col["kind"], strs)
            if col["kind"] == "cat":
                differs = np.array([o != s for o, s in zip(old_vals, strs)])
                old_s = old_vals
                kind = "cat"
            elif col["kind"] == "float":
                if parsed is None:                             # the master now has text where the obs had numbers
                    old_s = np.array([_float_str(v) for v in old_vals], dtype=object)
                    differs = np.array([o != s for o, s in zip(old_s, strs)])
                else:
                    differs = ~np.isclose(old_vals.astype(float), parsed, rtol=1e-12, atol=0, equal_nan=True)
                    old_s = np.array([_float_str(v) for v in old_vals], dtype=object)
            else:                                              # int / bool / other: only an unchanged column is allowed
                old_s = np.array([str(v) for v in old_vals], dtype=object)
                differs = np.array([o != s for o, s in zip(old_s, strs)])
                kind = col["kind"]
            differs &= present
            changed_idx = np.flatnonzero(differs)
            if col["kind"] not in ("cat", "float") and len(changed_idx):
                raise AnnotateError(f"obs column {c!r} has dtype {_dtype_name(col)} and would change; "
                                 f"only categorical and float64 mirror columns are supported")
            action = "rewrite" if len(changed_idx) else "keep"
            new_dtype = {"cat": "category", "float": "float64", "bool": "bool"}.get(kind, _dtype_name(col))
            if action == "keep":
                new_dtype = _dtype_name(col)
            plan = ColPlan(c, action, _dtype_name(col), new_dtype, strs,
                           n_samples_changed=int(len(changed_idx)),
                           n_cells_changed=int(cps[changed_idx].sum()),
                           changed=[{"sample_id": sample_ids[i], "old": str(old_s[i]), "new": str(strs[i])}
                                    for i in changed_idx])
            if col["kind"] == "cat":
                plan.old_categories = list(col["cats"])
            if action == "rewrite" and new_dtype == "category":
                plan.new_categories = _new_categories(strs, present)
                if not plan.new_categories:                    # blank for every cell: float64 NaN, as the released obs does
                    plan.new_dtype, plan.new_categories = "float64", None
            elif action == "keep" and col["kind"] == "cat":
                plan.new_categories = list(col["cats"])
            cols[c] = plan
        for c in new_cols:
            strs = np.where(present, sub[c].fillna("").to_numpy(dtype=object), "")
            kind, _ = _decide_new(c, None, strs[present])
            nonblank = (strs != "") & present
            plan = ColPlan(c, "add", None, {"cat": "category", "float": "float64", "bool": "bool"}[kind], strs,
                           n_samples_changed=int(nonblank.sum()), n_cells_changed=int(cps[nonblank].sum()))
            if kind == "cat":
                plan.new_categories = _new_categories(strs, present)
                if not plan.new_categories:                    # blank for every atlas cell: float64 NaN (schema parity)
                    plan.new_dtype, plan.new_categories = "float64", None
            cols[c] = plan

        # final column order: each new column goes right after its predecessor in the master's own column order
        final = [c for c in order if c not in dropped]
        mcols = [c for c in master.columns if c != KEY]
        for c in new_cols:
            i = mcols.index(c)
            pred = next((p for p in reversed(mcols[:i]) if p in final), None)
            final.insert(final.index(pred) + 1 if pred is not None else len(final), c)

        uns_removed = []
        if "uns" in f:
            for c, p in cols.items():
                key = f"{c}_colors"
                if (p.action == "rewrite" and p.old_categories is not None and p.new_categories is not None
                        and p.old_categories != p.new_categories and key in f["uns"]):
                    uns_removed.append(key)
            for c in dropped:
                if f"{c}_colors" in f["uns"]:
                    uns_removed.append(f"{c}_colors")
    return Plan(n_cells, sample_ids, cps, sid_codes, cols, final, excluded, uns_removed, order, dropped)


# --------------------------------------------------------------------------- #
# apply
# --------------------------------------------------------------------------- #
def _per_cell_values(p: ColPlan, plan: Plan):
    """The array/categorical to write for one planned column (per cell)."""
    strs = p.new_strings
    if p.new_dtype == "float64":
        per_sample = _parse_floats(strs)
        return per_sample[plan.sid_codes]
    if p.new_dtype == "bool":
        per_sample = np.array([s == "True" for s in strs])
        return per_sample[plan.sid_codes]
    cats = p.new_categories if p.new_categories is not None else _new_categories(strs, plan.cells_per_sample > 0)
    lookup = {c: i for i, c in enumerate(cats)}
    per_sample = np.array([lookup.get(s, -1) if s != "" else -1 for s in strs], dtype=np.int64)
    return pd.Categorical.from_codes(per_sample[plan.sid_codes], categories=pd.Index(cats, dtype=object))


def _write_column(obs, name, values):
    if name in obs:
        del obs[name]
    write_elem(obs, name, values, dataset_kwargs=GZIP)


def _check_destination(src: Path, dst: Path):
    if os.path.exists(dst) and os.path.samefile(src, dst):
        raise AnnotateError(f"{dst} is the source file: refusing to write in place")
    if os.path.realpath(dst) == os.path.realpath(src):
        raise AnnotateError(f"{dst} is the source file: refusing to write in place")
    if os.path.lexists(dst) or os.path.lexists(str(dst) + ".partial"):
        raise AnnotateError(f"{dst} (or {dst}.partial) exists: refusing to overwrite; choose a new versioned path")


def apply_annotation(src, dst, master_path, *, exclude=DEFAULT_EXCLUDE, allow_mirror=(), log=lambda *a: None) -> dict:
    """Copy ``src`` to ``dst`` and write the master's values into the copy's obs.  Returns a summary of what was written."""
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        raise AnnotateError(f"{src} is not a file")
    _check_destination(src, dst)
    st = os.stat(src)
    plan = plan_annotation(src, master_path, exclude=exclude, allow_mirror=allow_mirror)
    log(f"plan: {sum(p.action == 'rewrite' for p in plan.cols.values())} columns to rewrite, "
        f"{sum(p.action == 'add' for p in plan.cols.values())} to add, "
        f"{sum(p.action == 'keep' for p in plan.cols.values())} unchanged")
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(dst) + ".partial")
    try:
        log(f"copying {src} -> {partial}")
        shutil.copyfile(src, partial)
        shutil.copystat(src, partial, follow_symlinks=True)
        with _h5open(partial, "r+") as f:
            obs = f[OBS]
            for name, p in plan.cols.items():
                if p.action in ("rewrite", "add"):
                    _write_column(obs, name, _per_cell_values(p, plan))
            for name in plan.dropped:
                del obs[name]
            obs.attrs["column-order"] = plan.final_order
            for key in plan.uns_colors_removed:
                del f["uns"][key]
        with _h5open(partial) as f:                                       # the annotated obs must be readable and consistent
            got = list(read_elem(f[OBS]).columns)
            if got != plan.final_order:
                raise AnnotateError("annotated obs column order differs from the plan")
        os.replace(partial, dst)
    except BaseException:
        for p in (partial, dst):
            try:
                if os.path.lexists(p):
                    os.remove(p)
            except OSError:
                pass
        raise
    st_after = os.stat(src)
    summary = plan.summary()
    return {"n_cells": plan.n_cells, "n_samples": int((plan.cells_per_sample > 0).sum()),
            "mirror_columns": summary["mirror_columns"], "new_columns": summary["new_columns"],
            "excluded_columns": summary["excluded_columns"], "final_column_order": summary["final_column_order"],
            "uns_colors_removed": summary["uns_colors_removed"],
            "dropped_columns": summary["dropped_columns"],
            "src_unchanged": bool(st.st_size == st_after.st_size and st.st_mtime_ns == st_after.st_mtime_ns)}


# --------------------------------------------------------------------------- #
# verify
# --------------------------------------------------------------------------- #
def _attr_eq(a, b) -> bool:
    if isinstance(a, h5py.Empty) or isinstance(b, h5py.Empty):
        return isinstance(a, h5py.Empty) and isinstance(b, h5py.Empty)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return np.array_equal(np.asarray(a), np.asarray(b))
        except Exception:
            return False
    return bool(a == b)


def _attrs_eq(x, y) -> bool:
    if set(x.attrs.keys()) != set(y.attrs.keys()):
        return False
    return all(_attr_eq(x.attrs[k], y.attrs[k]) for k in x.attrs.keys())


def _walk(f, skip_prefix="/obs"):
    out = {}

    def visit(name, obj):
        path = "/" + name
        if path == skip_prefix or path.startswith(skip_prefix + "/"):
            return
        out[path] = obj

    f.visititems(visit)
    return out


def _ds_props(ds):
    return {"shape": ds.shape, "dtype": str(ds.dtype), "chunks": ds.chunks, "compression": ds.compression,
            "compression_opts": ds.compression_opts, "shuffle": ds.shuffle, "fletcher32": ds.fletcher32,
            "scaleoffset": ds.scaleoffset, "fillvalue": None if ds.fillvalue is None else repr(ds.fillvalue),
            "maxshape": ds.maxshape}


def structure_diff(src, dst, expect_removed=()) -> list:
    problems = []
    with _h5open(src) as a, _h5open(dst) as b:
        ta, tb = _walk(a), _walk(b)
        gone = set(ta) - set(tb)
        extra = set(tb) - set(ta)
        expected = {f"/uns/{k}" for k in expect_removed}
        for p in sorted(gone - expected):
            problems.append(f"missing in annotated file: {p}")
        for p in sorted(expected - gone):
            problems.append(f"expected removal did not happen: {p}")
        for p in sorted(extra):
            problems.append(f"unexpected new object in annotated file: {p}")
        for p in sorted(set(ta) & set(tb)):
            x, y = ta[p], tb[p]
            if isinstance(x, h5py.Dataset) != isinstance(y, h5py.Dataset):
                problems.append(f"{p}: group vs dataset")
            elif isinstance(x, h5py.Dataset):
                if _ds_props(x) != _ds_props(y):
                    problems.append(f"{p}: dataset properties differ {_ds_props(x)} vs {_ds_props(y)}")
            if not _attrs_eq(x, y):
                problems.append(f"{p}: attributes differ")
        for k in set(a.attrs.keys()) | set(b.attrs.keys()):
            if not (k in a.attrs and k in b.attrs and _attr_eq(a.attrs[k], b.attrs[k])):
                problems.append(f"root attribute {k} differs")
    return problems


def dataset_digest(ds) -> tuple[str, int]:
    """sha256 of the dataset's decompressed content streamed in ~64 MiB blocks; (hex, n_bytes).  The bytes are the
    little-endian array bytes, so the digest of a float32 CSR ``data`` equals the sha256 of the same values in a raw file.
    dtype and shape are compared separately (``_digest_task``)."""
    h = hashlib.sha256()
    if ds.shape is None:
        return h.hexdigest(), 0
    n = 0
    if ds.shape == ():
        v = ds[()]
        raw = v.tobytes() if isinstance(v, np.generic) else (v if isinstance(v, bytes) else str(v).encode())
        h.update(raw)
        return h.hexdigest(), len(raw)
    string_like = ds.dtype.kind == "O"
    if len(ds) == 0:
        return h.hexdigest(), 0
    row_bytes = max(1, ds.dtype.itemsize if not string_like else 16) * int(np.prod(ds.shape[1:], dtype=np.int64))
    rows = max(1, BLOCK_BYTES // row_bytes)
    if ds.chunks:
        rows = max(ds.chunks[0], (rows // ds.chunks[0]) * ds.chunks[0])
    rd = ds.asstr() if string_like and h5py.check_string_dtype(ds.dtype) is not None else ds
    for start in range(0, ds.shape[0], rows):
        blk = rd[start:start + rows]
        if string_like:
            raw = b"\x00".join(str(x).encode("utf-8") for x in blk.ravel()) + b"\x00"
        else:
            raw = np.ascontiguousarray(blk).tobytes()
        h.update(raw)
        n += len(raw)
    return h.hexdigest(), n


def _digest_task(args):
    path, name = args
    with _h5open(path) as f:
        ds = f[name]
        return name, *dataset_digest(ds), str(ds.dtype), str(ds.shape)


def _content_digests(src, dst, workers, skip=()):
    """Digests of every dataset outside /obs, except the ``skip`` paths (the uns colour lists removed from the copy)."""
    with _h5open(src) as f:
        names = sorted(p for p, o in _walk(f).items() if isinstance(o, h5py.Dataset) and p not in set(skip))
    jobs = [(src, n) for n in names] + [(dst, n) for n in names]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            res = list(ex.map(_digest_task, jobs, chunksize=1))
    else:
        res = [_digest_task(j) for j in jobs]
    a = {n: (h, nb, dt, sh) for n, h, nb, dt, sh in res[:len(names)]}
    b = {n: (h, nb, dt, sh) for n, h, nb, dt, sh in res[len(names):]}
    return names, a, b


def _check(report, name, fn):
    try:
        ok, detail = fn()
    except Exception as e:                                  # a failed check must be reported, never crash the run
        ok, detail = False, f"{type(e).__name__}: {e}"
    report["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    return ok


def _cat_strings(col):
    cats = col["cats"]
    out = np.where(col["codes"] >= 0, cats[np.maximum(col["codes"], 0)] if len(cats) else "", "")
    return out.astype(object)


def _open_checks(report, dst, plan):
    """The two 'it opens' checks.  scanpy.read_h5ad IS anndata.read_h5ad, so one backed open serves both (on the 44 GB
    file it is slow and needs a lot of memory: it materialises .raw, see export_seurat.py)."""
    import resource
    t0 = time.time()
    opened = {}

    def anndata_open():
        import anndata as ad
        a = ad.read_h5ad(dst, backed="r")
        opened["a"] = a
        ok = a.n_obs == plan.n_cells and list(a.obs.columns) == plan.final_order and a.isbacked
        return ok, f"{a.n_obs} x {a.n_vars}, {a.obs.shape[1]} obs columns, backed X, raw={'yes' if a.raw is not None else 'no'}"
    _check(report, "opens_with_anndata_backed", anndata_open)

    def scanpy_open():
        import scanpy as sc
        from importlib.metadata import version
        a = opened["a"]
        key = next(c for c, p in plan.cols.items() if p.action == "add")
        vc = sc.get.obs_df(a, keys=[key])[key].value_counts(dropna=False)
        return len(vc) > 0, f"scanpy {version('scanpy')}: obs_df({key!r}) -> {len(vc)} levels on the backed object"
    _check(report, "opens_with_scanpy", scanpy_open)
    if "a" in opened:
        opened["a"].file.close()
    report["open_seconds"] = round(time.time() - t0, 1)
    report["peak_rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2)     # Linux: KiB


def open_check_annotation(src, dst, master_path, *, exclude=DEFAULT_EXCLUDE, allow_mirror=(),
                     log=lambda *a: None) -> dict:
    """Only the 'opens with anndata (backed) and scanpy' checks (a separate step: on the full-size file it is slow)."""
    report = {"ok": False, "checks": [], "src": str(src), "dst": str(dst)}
    plan = plan_annotation(src, master_path, exclude=exclude, allow_mirror=allow_mirror)
    _open_checks(report, dst, plan)
    report["ok"] = all(c["ok"] for c in report["checks"])
    return report


def verify_annotation(src, dst, master_path, *, exclude=DEFAULT_EXCLUDE, workers=1,
                 open_check=False, allow_mirror=(), log=lambda *a: None) -> dict:
    """Independent check of a annotated file against the original ``src`` and the master."""
    report = {"ok": False, "checks": [], "src": str(src), "dst": str(dst)}
    plan = plan_annotation(src, master_path, exclude=exclude, allow_mirror=allow_mirror)

    _check(report, "non_obs_structure", lambda: (lambda pr: (not pr, pr[:20] or "same objects, dtypes, shapes, chunks, "
                                                                                 "filters and attributes outside /obs"))(
        structure_diff(src, dst, expect_removed=plan.uns_colors_removed)))

    def content():
        names, a, b = _content_digests(src, dst, workers, skip=[f"/uns/{k}" for k in plan.uns_colors_removed])
        bad = [n for n in names if a[n] != b[n]]
        total = sum(v[1] for v in a.values())
        report["non_obs_digests"] = [{"dataset": n, "sha256": a[n][0], "bytes": a[n][1], "dtype": a[n][2],
                                      "shape": a[n][3]} for n in names]
        return (not bad, {"mismatched": bad[:20]} if bad else
                f"{len(names)} datasets, {total/1e9:.2f} GB decompressed, sha256 identical")
    _check(report, "non_obs_content_sha256", content)

    with _h5open(src) as fa, _h5open(dst) as fb:
        oa, ob = fa[OBS], fb[OBS]

        def index_order():
            ia, ib = oa["_index"][:], ob["_index"][:]
            if len(ia) != len(ib) or not np.array_equal(ia, ib):
                return False, "cell index differs or is reordered"
            sa, sb = _load_col(oa[KEY]), _load_col(ob[KEY])
            same = np.array_equal(sa["codes"], sb["codes"]) and list(sa["cats"]) == list(sb["cats"])
            return same, f"{len(ia)} cells, index and {KEY} identical" if same else f"{KEY} differs"
        _check(report, "obs_index_and_order", index_order)

        def column_order():
            got = [hdf5_str(c) for c in ob.attrs["column-order"]]
            members = [k for k in ob.keys() if k != "_index"]
            ok = got == plan.final_order and sorted(got) == sorted(members)
            return ok, "column-order == plan and == group members" if ok else {"got": got[:10], "members": len(members)}
        _check(report, "obs_column_order", column_order)

        def non_meta():
            bad = []
            for c in plan.obs_order:
                p = plan.cols.get(c)
                if c in plan.dropped or (p is not None and p.action == "rewrite"):
                    continue
                try:
                    x, y = read_elem(oa[c]), read_elem(ob[c])
                    pd.testing.assert_series_equal(pd.Series(x), pd.Series(y), check_exact=True)
                except Exception as e:
                    bad.append(f"{c}: {str(e).splitlines()[0][:100]}")
            n = len([c for c in plan.obs_order if c not in plan.dropped and not (c in plan.cols and plan.cols[c].action == "rewrite")])
            return (not bad, bad[:20] or f"{n} obs columns identical in values, dtype and categories")
        _check(report, "obs_non_metadata_columns_identical", non_meta)

        def meta_vs_master():
            bad = []
            for c, p in plan.cols.items():
                col = _load_col(ob[c]) if c in ob else None
                if col is None:
                    bad.append(f"{c}: absent")
                    continue
                if _dtype_name(col) != p.new_dtype:
                    bad.append(f"{c}: dtype {_dtype_name(col)} != {p.new_dtype}")
                    continue
                want = p.new_strings[plan.sid_codes]
                if col["kind"] == "cat":
                    got = _cat_strings(col)
                    n_bad = int((got != want).sum())
                elif col["kind"] == "float":
                    wf = _parse_floats(want)
                    n_bad = int((~np.isclose(col["values"], wf, rtol=1e-12, atol=0, equal_nan=True)).sum()) \
                        if wf is not None else len(want)
                elif col["kind"] == "bool":
                    n_bad = int((col["values"] != (want == "True")).sum())
                else:
                    n_bad = len(want)
                if n_bad:
                    bad.append(f"{c}: {n_bad} cells differ from the master")
            return (not bad, bad[:20] or f"{len(plan.cols)} metadata columns equal the master for every cell")
        _check(report, "obs_metadata_equals_master", meta_vs_master)

        def uns_colors():
            bad = []
            if "uns" in fb:
                for k in fb["uns"].keys():
                    m = re.match(r"^(.*)_colors$", k)
                    if m and m.group(1) in ob and isinstance(ob[m.group(1)], h5py.Group):
                        n_cat = len(ob[m.group(1)]["categories"])
                        if fb["uns"][k].shape[0] != n_cat:
                            bad.append(f"{k}: {fb['uns'][k].shape[0]} colours for {n_cat} categories")
            return (not bad, bad or "every uns *_colors entry matches its obs column")
        _check(report, "uns_colors_consistent", uns_colors)

    if open_check:
        _open_checks(report, dst, plan)

    report["ok"] = all(c["ok"] for c in report["checks"])
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _exclude(args):
    return tuple(x for x in (args.exclude or "").split(",") if x)


def _common(p, need_dst):
    p.add_argument("--src", required=True)
    p.add_argument("--master", required=True, help="metadata_master_full.tsv of the release")
    p.add_argument("--exclude", default=",".join(DEFAULT_EXCLUDE), help="master columns that stay out of the obs (removed from the copy when the source has them)")
    p.add_argument("--allow-mirror", default="", help="comma-separated master columns that may overwrite obs columns that are "
                   "not among the known metadata mirrors (a guard against clobbering pipeline-computed columns)")
    if need_dst:
        p.add_argument("--dst", required=True)


def _print_checks(rep):
    for c in rep["checks"]:
        print(time.strftime("[%H:%M:%S]"), ("PASS " if c["ok"] else "FAIL ") + c["name"] + ": "
              + json.dumps(c["detail"], default=str)[:300], flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    _common(p, False)
    p = sub.add_parser("apply")
    _common(p, True)
    p = sub.add_parser("verify")
    _common(p, True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--open-check", action="store_true")
    p = sub.add_parser("open-check")
    _common(p, True)
    p = sub.add_parser("run")
    _common(p, True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--open-check", action="store_true")
    args = ap.parse_args(argv)
    ex = _exclude(args)
    allow = tuple(x for x in (args.allow_mirror or "").split(",") if x)

    def say(*a):
        print(time.strftime("[%H:%M:%S]"), *a, flush=True)

    try:
        if args.cmd == "plan":
            plan = plan_annotation(args.src, args.master, exclude=ex, allow_mirror=allow)
            s = plan.summary()
            for c, d in s["columns"].items():
                if d["action"] != "keep":
                    say(f"{d['action']:7s} {c:34s} {d['old_dtype']} -> {d['new_dtype']:9s} "
                        f"samples {d['n_samples_changed']:4d}  cells {d['n_cells_changed']:8d}")
            say(f"{len(s['mirror_columns'])} mirror columns, {len(s['new_columns'])} new, excluded {s['excluded_columns']}")
            return 0
        if args.cmd == "open-check":
            rep = open_check_annotation(args.src, args.dst, args.master, exclude=ex, allow_mirror=allow, log=say)
            _print_checks(rep)
            return 0 if rep["ok"] else 1
        if args.cmd in ("apply", "run"):
            m = apply_annotation(args.src, args.dst, args.master, exclude=ex, allow_mirror=allow, log=say)
            say(f"wrote {args.dst}")
            if not m["src_unchanged"]:
                say("WARNING: the source file's size/mtime changed while it was being read")
        if args.cmd in ("verify", "run"):
            rep = verify_annotation(args.src, args.dst, args.master, exclude=ex, workers=args.workers,
                               open_check=args.open_check, allow_mirror=allow, log=say)
            _print_checks(rep)
            return 0 if rep["ok"] else 1
        return 0
    except AnnotateError as e:
        print(f"ABORT: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
