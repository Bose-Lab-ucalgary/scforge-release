#!/usr/bin/env python3
"""Write the per-cell export ``10_report/stats/full_obs_metadata.csv.gz`` from the ANNOTATED atlas obs.

The downstream workflow writes that file from the atlas it produced, as ``adata.obs.to_csv(..., index=True,
compression='gzip')``: index label '' plus the obs columns, ``sample_id`` ... ``marker_coarse_h``.  This tool writes the export from
the annotated obs:

  1. writes the new file from the ANNOTATED obs with the same call, so the format is the downstream report's;
  2. uses the template's column convention: the template's columns in obs order, plus the columns the annotation ADDED (columns
     appended to the obs after the report was written are not in the template and are not added; ``--all-columns`` writes
     every obs column instead);
  3. verifies the result: header, rows and index against the annotated obs, every unannotated column equal to the template row
     for row, every annotated or added column constant per sample and equal to the master.

    python release/write_full_obs_csv.py --h5ad ANNOTATED --src ORIGINAL --master M --template OLD.csv.gz --out NEW.csv.gz
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import annotate_atlas_obs as pao  # noqa: E402
from scforge.utils import hdf5_str, sha256_file  # noqa: E402

CSV_NAME = "full_obs_metadata.csv.gz"
CHUNK = 100_000


# --------------------------------------------------------------------------- #
# columns
# --------------------------------------------------------------------------- #
def read_template_header(path, exclude=pao.DEFAULT_EXCLUDE) -> list[str]:
    """The data columns of the template export (the index label is the empty string), without the columns the release leaves out."""
    with gzip.open(path, "rt", newline="") as fh:
        header = next(csv.reader(fh))
    if not header or header[0] != "":
        raise SystemExit(f"{path}: the first header field is {header[:1]!r}, expected the empty index label")
    return [c for c in header[1:] if c not in exclude]


def choose_columns(obs_columns, template_columns, added_columns, all_columns=False) -> list[str]:
    """The template's columns plus the added ones, in the annotated obs order (or every obs column)."""
    obs_columns = list(obs_columns)
    if all_columns:
        return obs_columns
    missing = [c for c in template_columns if c not in obs_columns]
    if missing:
        raise SystemExit(f"template columns missing from the annotated obs: {missing[:10]}")
    keep = set(template_columns) | set(added_columns)
    return [c for c in obs_columns if c in keep]


def _obs_columns_and_index(h5ad):
    with pao._h5open(h5ad) as f:
        obs = f[pao.OBS]
        cols = pao._obs_order(obs)
        idx = np.array([hdf5_str(x) for x in obs["_index"][:]], dtype=object)
    return cols, idx


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #
def _stream_sha256(path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with gzip.open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def write_full_obs_csv(h5ad, out_csv, columns, *, chunksize=CHUNK, log=lambda *a: None) -> dict:
    """``obs[columns].to_csv(out_csv, index=True, compression='gzip')`` -- the call 10_compile_report.py made."""
    with pao._h5open(h5ad) as f:
        obs = pao.read_elem(f[pao.OBS])
    missing = [c for c in columns if c not in obs.columns]
    if missing:
        raise SystemExit(f"columns missing from {h5ad}: {missing[:10]}")
    out_csv = Path(out_csv)
    tmp = Path(str(out_csv) + ".partial")
    t = time.time()
    try:
        obs[columns].to_csv(tmp, index=True, compression="gzip", chunksize=chunksize)
        os.replace(tmp, out_csv)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    log(f"wrote {out_csv} ({len(obs):,} rows x {len(columns)} columns) in {time.time() - t:.0f}s")
    return {"n_rows": int(len(obs)), "n_columns": len(columns), "seconds": round(time.time() - t, 1)}


def check_format_fidelity(original_h5ad, template_csv, scratch_csv, *, chunksize=CHUNK) -> dict:
    """Regenerate the template from the ORIGINAL obs with the same call; the decompressed streams must be identical."""
    cols = read_template_header(template_csv, exclude=())          # the template as it is, every column
    scratch_csv = Path(scratch_csv)
    write_full_obs_csv(original_h5ad, scratch_csv, cols, chunksize=chunksize)
    try:
        a, na = _stream_sha256(template_csv)
        b, nb = _stream_sha256(scratch_csv)
    finally:
        scratch_csv.unlink(missing_ok=True)
    return {"ok": a == b and na == nb, "sha256_template": a, "sha256_regenerated": b, "bytes": na,
            "n_columns": len(cols)}


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #
def verify_full_obs_csv(out_csv, template_csv, annotated_h5ad, src_h5ad, master, *, exclude=pao.DEFAULT_EXCLUDE,
                        all_columns=False, chunksize=CHUNK) -> dict:
    report = {"ok": False, "checks": [], "path": str(out_csv)}
    plan = pao.plan_annotation(src_h5ad, master, exclude=exclude)
    added_columns = [c for c, p in plan.cols.items() if p.action == "add"]
    tmpl_cols = read_template_header(template_csv, exclude)
    obs_cols, obs_index = _obs_columns_and_index(annotated_h5ad)
    expected = choose_columns(obs_cols, tmpl_cols, added_columns, all_columns)
    annotated_set = {c for c, p in plan.cols.items() if p.action in ("rewrite", "add")}
    tmpl_set = set(tmpl_cols)
    cols_u = [c for c in expected if c in tmpl_set and c not in annotated_set]
    cols_p = [c for c in expected if c in annotated_set]
    n_obs = len(obs_index)
    exp_sid = np.array(plan.sample_ids, dtype=object)[plan.sid_codes]
    sid_code = {s: i for i, s in enumerate(plan.sample_ids)}

    with gzip.open(out_csv, "rt", newline="") as fh:
        header = next(csv.reader(fh))
    ok_header = header == [""] + expected
    report["checks"].append({"name": "header", "ok": ok_header,
                             "detail": f"{len(header) - 1} columns, template's + added, annotated obs order" if ok_header else
                             {"missing": [c for c in expected if c not in header][:10],
                              "unexpected": [c for c in header[1:] if c not in expected][:10]}})
    if not ok_header:
        report["ok"] = False
        return report

    bad_index = bad_sid = bad_unannotated = 0
    first_bad_u = None
    n_rows = 0
    parts = []
    out_it = pd.read_csv(out_csv, dtype=str, keep_default_na=False, index_col=0, chunksize=chunksize)
    tm_it = pd.read_csv(template_csv, dtype=str, keep_default_na=False, index_col=0, chunksize=chunksize)
    for oc, tc in zip(out_it, tm_it):
        a, b = n_rows, n_rows + len(oc)
        if b > n_obs or len(tc) != len(oc):
            bad_index += len(oc)
            n_rows = b
            continue
        bad_index += int((oc.index.values != obs_index[a:b]).sum()) + int((tc.index.values != oc.index.values).sum())
        bad_sid += int((oc["sample_id"].values != exp_sid[a:b]).sum())
        if cols_u:
            ne = (oc[cols_u].values != tc[cols_u].values)               # values only: the index is checked above
            if ne.any():
                bad_unannotated += int(ne.any(axis=1).sum())
                if first_bad_u is None:
                    first_bad_u = cols_u[int(np.argwhere(ne)[0][1])]
        if cols_p:
            parts.append(oc[["sample_id"] + cols_p].drop_duplicates())
        n_rows = b
    report["n_rows"] = n_rows
    report["checks"].append({"name": "rows_and_index", "ok": n_rows == n_obs and bad_index == 0 and bad_sid == 0,
                             "detail": f"{n_rows} rows vs {n_obs} cells; {bad_index} index mismatches; {bad_sid} sample_id mismatches"})
    report["checks"].append({"name": "unannotated_columns_equal_the_template", "ok": bad_unannotated == 0,
                             "detail": f"{len(cols_u)} columns identical to the template row for row" if not bad_unannotated
                             else f"{bad_unannotated} rows differ (first column {first_bad_u})"})

    problems = []
    if cols_p:
        uniq = pd.concat(parts).drop_duplicates()
        multi = uniq["sample_id"][uniq["sample_id"].duplicated()].unique()
        if len(multi):
            problems.append(f"{len(multi)} samples have more than one value of a annotated column (e.g. {list(multi[:3])})")
        for _, row in uniq.drop_duplicates("sample_id").iterrows():
            code = sid_code.get(row["sample_id"])
            if code is None:
                problems.append(f"unknown sample {row['sample_id']}")
                continue
            for c in cols_p:
                want, got = plan.cols[c].new_strings[code], row[c]
                kind = plan.cols[c].new_dtype
                if kind == "float64":
                    wf = pao._parse_floats([want])
                    wf = np.nan if wf is None else wf[0]
                    gf = pao._parse_floats([got])
                    gf = np.nan if gf is None else gf[0]
                    ok = bool(np.isclose(wf, gf, rtol=1e-12, atol=0, equal_nan=True))
                else:
                    ok = got == want
                if not ok:
                    problems.append(f"{row['sample_id']}.{c}: csv {got!r} vs master {want!r}")
    report["checks"].append({"name": "annotated_columns_equal_the_master", "ok": not problems,
                             "detail": problems[:10] if problems else f"{len(cols_p)} annotated or added columns: one value per sample, equal to the master"})
    report["ok"] = all(c["ok"] for c in report["checks"])
    return report


# --------------------------------------------------------------------------- #
# one-shot
# --------------------------------------------------------------------------- #
def run(annotated_h5ad, template_csv, out_csv, *, src_h5ad, master, all_columns=False,
        exclude=pao.DEFAULT_EXCLUDE, fidelity=True, chunksize=CHUNK, log=lambda *a: None) -> dict:
    out_csv = Path(out_csv)
    if out_csv.exists():
        raise SystemExit(f"{out_csv} exists: refusing to overwrite")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    plan = pao.plan_annotation(src_h5ad, master, exclude=exclude)
    added_columns = [c for c, p in plan.cols.items() if p.action == "add"]
    obs_cols, _ = _obs_columns_and_index(annotated_h5ad)
    columns = choose_columns(obs_cols, read_template_header(template_csv, exclude), added_columns, all_columns)
    wrote = write_full_obs_csv(annotated_h5ad, out_csv, columns, chunksize=chunksize, log=log)
    log("verifying")
    rep = verify_full_obs_csv(out_csv, template_csv, annotated_h5ad, src_h5ad, master,
                              exclude=exclude, all_columns=all_columns, chunksize=chunksize)
    if fidelity:
        log("format fidelity (regenerate the template from the original obs)")
        fid = check_format_fidelity(src_h5ad, template_csv, out_csv.with_name(f".{out_csv.name}.fidelity.gz"), chunksize=chunksize)
        rep["checks"].append({"name": "format_fidelity", "ok": fid["ok"],
                              "detail": f"template regenerated from the original obs: sha256 {'equal' if fid['ok'] else 'DIFFERENT'} "
                                        f"({fid['bytes']:,} bytes, {fid['n_columns']} columns)"})
    rep.update({"sha256": sha256_file(out_csv), "size": out_csv.stat().st_size, "n_columns": len(columns), "columns": columns,
                "template": Path(template_csv).name, "template_sha256": sha256_file(template_csv), "seconds_write": wrote["seconds"]})
    rep["ok"] = all(c["ok"] for c in rep["checks"])
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", required=True, help="the ANNOTATED atlas")
    ap.add_argument("--src", required=True, help="the ORIGINAL atlas (plan for the master strings; format fidelity)")
    ap.add_argument("--master", required=True)
    ap.add_argument("--template", required=True, help="the existing full_obs_metadata.csv.gz (column convention)")
    ap.add_argument("--out", required=True, help="the new full_obs_metadata.csv.gz (must not exist)")
    ap.add_argument("--all-columns", action="store_true")
    ap.add_argument("--no-fidelity", action="store_true")
    args = ap.parse_args(argv)
    say = lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)
    rep = run(args.h5ad, args.template, args.out, src_h5ad=args.src, master=args.master, all_columns=args.all_columns,
              fidelity=not args.no_fidelity, log=say)
    for c in rep["checks"]:
        say(("PASS " if c["ok"] else "FAIL ") + c["name"] + ": " + json.dumps(c["detail"], default=str)[:300])
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
