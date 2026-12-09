#!/usr/bin/env python3
"""ONE atomic X-safe obs append of the validation-campaign per-cell columns into the atlas.

Appends 7 obs columns to an atlas h5ad IN PLACE WITHOUT touching X (the h5 groups of X are never opened for writing):
  consensus3_label, consensus3_conf, consensus3_nagree  (marker + two read-outs of the HNSCC CellTypist model: consensus + confidence tier)
  l2_subtype, l2_compartment                            (immune L2 subtypes)
  hpv_cell_infected                                     (per-cell HPV ≥2-cell/≥2-UMI tag)
  malignant_call                                        (Numbat CNV; validation SUBSET = 12 samples, "NA" elsewhere)

Alignment is VERIFIED before any write:
  * consensus3 / l2 parquets are positional (atlas obs order): consensus3_label must agree with
    consensus_coarse for > 85% of cells, and l2_compartment with consensus_coarse for > 99% of
    immune cells.
  * hpv parquet is (sample_id, cell_id)-keyed, exact atlas order.
  * malignant_call is joined by (sample_id, cell_id) from validation/numbat_out/*.cnv.h5ad.
Idempotent (deletes+rewrites if a column already exists); verifies read-back of every column.
Usage: append_validation_obs.py --atlas FILE [--out-dir DIR]
  --atlas    REQUIRED, deliberately without a default: the file is modified in place, so give a COPY of
             the atlas (the copy keeps the finished atlas unchanged).
  --out-dir  default $HNSCOPE_OUT_DIR; reads <out-dir>/validation/stats/{consensus3_obs,l2_subtype,hpv_percell_obs}.parquet
             and <out-dir>/validation/numbat_out/*.cnv.h5ad
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, h5py, anndata as ad

from scforge import validation_io as vio

ap = argparse.ArgumentParser(description="Append the validation obs columns to a COPY of the atlas (in place)")
ap.add_argument("--atlas", required=True, help="the atlas h5ad to modify IN PLACE (give a copy)")
ap.add_argument("--out-dir", default=None, help="output root of the validation run (default: $HNSCOPE_OUT_DIR)")
ARGS = ap.parse_args()
try:
    R = vio.out_dir(ARGS.out_dir)
except vio.MissingInput as e:
    sys.exit(f"error: {e}")
H5 = Path(ARGS.atlas)
S = R / "validation/stats"
NUMBAT = R / "validation/numbat_out"
for _needed in (H5, S, NUMBAT):
    if not _needed.exists():
        sys.exit(f"error: {_needed} not found (docs/validation.md lists the steps that write it)")
_CAT_ENC_VER = "0.2.0"


# ---- read atlas obs order (h5py; never touches X) ----------------------------
obscol = vio.read_obs_col


with h5py.File(H5, "r") as f:
    nobs = int(tuple(f["X"].attrs["shape"])[0])
    names = vio.obs_index(f)
    sid = obscol(f, "sample_id")
    cons = obscol(f, "consensus_coarse")
print(f"atlas obs: {nobs:,} cells", flush=True)

# ---- load + verify the positional parquets -----------------------------------
c3 = pd.read_parquet(S / "consensus3_obs.parquet")
l2 = pd.read_parquet(S / "l2_subtype.parquet")
hp = pd.read_parquet(S / "hpv_percell_obs.parquet")
for nm, df in [("consensus3", c3), ("l2", l2), ("hpv", hp)]:
    assert len(df) == nobs, f"{nm} len {len(df)} != atlas {nobs} — REFUSING"

# positional alignment guards (fail-loud, not assumed)
agree = (c3["consensus3_label"].astype(str).to_numpy() == cons).mean()
assert agree > 0.85, f"consensus3 positional agreement {agree:.2f} too low — alignment broken, REFUSING"
imm = np.isin(l2["l2_compartment"].astype(str).to_numpy(), ["T_cell", "NK", "Myeloid", "B_cell"])
l2match = (l2["l2_compartment"].astype(str).to_numpy()[imm] == cons[imm]).mean()
assert l2match > 0.99, f"l2_compartment vs consensus_coarse {l2match:.3f} — alignment broken, REFUSING"
# hpv parquet keyed-order check
assert (hp["cell_id"].astype(str).to_numpy() == names).all() and \
       (hp["sample_id"].astype(str).to_numpy() == sid).all(), "hpv parquet order != atlas — REFUSING"
print(f"alignment verified: consensus3 {100*agree:.1f}%, l2 {100*l2match:.1f}%, hpv exact", flush=True)

# ---- build malignant_call full-length (NA outside the 12-sample panel) --------
atlas_key = pd.MultiIndex.from_arrays([sid, names], names=["sample_id", "cell_id"])
mrows = []
for p in sorted(NUMBAT.glob("*.cnv.h5ad")):
    with h5py.File(p, "r") as f:
        nm = vio.obs_index(f)
        mc = obscol(f, "malignant_call"); ssid = obscol(f, "sample_id")
    mrows.append(pd.DataFrame({"sample_id": ssid, "cell_id": nm, "malignant_call": mc}))
mdf = pd.concat(mrows, ignore_index=True).set_index(["sample_id", "cell_id"])
malignant_call = pd.Series("NA", index=atlas_key)
common = atlas_key.intersection(mdf.index)
malignant_call.loc[common] = mdf.loc[common, "malignant_call"]
malignant_call = malignant_call.to_numpy().astype(str)
n_called = int((malignant_call != "NA").sum())
assert n_called == len(mdf), f"malignant_call mapped {n_called} != numbat cells {len(mdf)} — REFUSING"
print(f"malignant_call: {n_called:,} cells over {len(mrows)} panel samples; "
      f"malignant={int((malignant_call=='malignant').sum()):,}", flush=True)

# ---- safe-append helpers (X untouched) ---------------------------------------
def _order(obs, name):
    # Always register in column-order. If the attr were absent, anndata cannot read obs at all,
    # so build it from the existing keys rather than silently orphaning the new column.
    existing = list(obs.attrs["column-order"]) if "column-order" in obs.attrs else \
        [k for k in obs.keys() if k != name]
    obs.attrs["column-order"] = np.array([c for c in existing if c != name] + [name], dtype=object)

def append_categorical(name, values_str):
    with h5py.File(H5, "a") as f:
        obs = f["obs"]
        if name in obs: del obs[name]
        cats, codes = np.unique(values_str, return_inverse=True)
        g = obs.create_group(name)
        g.attrs["encoding-type"] = "categorical"; g.attrs["encoding-version"] = _CAT_ENC_VER
        g.attrs["ordered"] = False
        g.create_dataset("categories", data=np.array(cats, dtype=h5py.string_dtype("utf-8")))
        g.create_dataset("codes", data=codes.astype("int32"))
        _order(obs, name)

def append_bool(name, values_bool):
    with h5py.File(H5, "a") as f:
        obs = f["obs"]
        if name in obs: del obs[name]
        d = obs.create_dataset(name, data=values_bool.astype("|b1"))
        d.attrs["encoding-type"] = "array"; d.attrs["encoding-version"] = "0.2.0"
        _order(obs, name)

def append_int(name, values_int):
    with h5py.File(H5, "a") as f:
        obs = f["obs"]
        if name in obs: del obs[name]
        d = obs.create_dataset(name, data=values_int.astype("int32"))
        d.attrs["encoding-type"] = "array"; d.attrs["encoding-version"] = "0.2.0"
        _order(obs, name)

# ---- write all 7 columns ------------------------------------------------------
append_categorical("consensus3_label", c3["consensus3_label"].astype(str).to_numpy())
append_categorical("consensus3_conf", c3["consensus3_conf"].astype(str).to_numpy())
append_int("consensus3_nagree", c3["consensus3_nagree"].to_numpy())
append_categorical("l2_subtype", l2["l2_subtype"].astype(str).to_numpy())
append_categorical("l2_compartment", l2["l2_compartment"].astype(str).to_numpy())
append_bool("hpv_cell_infected", hp["hpv_cell_infected"].to_numpy())
append_categorical("malignant_call", malignant_call)
print("wrote 7 obs columns; verifying read-back ...", flush=True)

# ---- verify read-back (backed, no X load) ------------------------------------
o = ad.read_h5ad(H5, backed="r").obs
for c in ["consensus3_label", "consensus3_conf", "consensus3_nagree", "l2_subtype",
          "l2_compartment", "hpv_cell_infected", "malignant_call"]:
    assert c in o.columns, f"{c} missing after write"
assert len(o) == nobs
assert int(o["hpv_cell_infected"].sum()) == int(hp["hpv_cell_infected"].sum()), "hpv mismatch"
assert int((o["malignant_call"].astype(str) != "NA").sum()) == n_called, "malignant_call mismatch"
assert (o["consensus3_label"].astype(str).to_numpy() == c3["consensus3_label"].astype(str).to_numpy()).all()
print("READBACK OK:")
print("  consensus3_conf:", o["consensus3_conf"].value_counts().to_dict())
print("  malignant_call :", o["malignant_call"].value_counts().to_dict())
print("  hpv_cell_infected:", int(o["hpv_cell_infected"].sum()), "infected")
print("APPEND_VALIDATION_OBS_DONE", flush=True)
