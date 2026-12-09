#!/usr/bin/env python3
"""
Download all FASTQ files for one SRX (experiment), with SRA extraction as the
primary method for 10x single-cell data.

Strategy (--mode auto, the default):
  1. prefetch + fasterq-dump --include-technical --split-files. This correctly
     extracts I1/R1(barcode)/R2(cDNA) from 10x deposits, whereas ENA's
     automatic FASTQ reconstruction often drops barcode reads.
  2. If SRA extraction fails (tools missing, prefetch error, etc.) → fall back
     to ENA HTTP download.

Whether a deposit actually contains a barcode read is judged downstream by
PREPARE / Cell Ranger on the produced FASTQs, not by a pre-download heuristic.
Length-based pre-checks (e.g. "is there a 24-35bp read") give false negatives
for long-R1 10x submissions where R1 was sequenced to 150bp and the barcode
is embedded in positions 1-28.

Reads the SRX record from a consolidated study_srx_records.json (the
aggregator's output) by experiment_accession lookup. Writes all FASTQs into
${outdir}/${srx}/ preserving SRR-prefixed filenames.

Exit codes:
  0 -- all runs succeeded
  1 -- some or all runs failed
  2 -- the SRX was not found in the records JSON
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def md5_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# ENA download
# ---------------------------------------------------------------------------

def normalize_ena_url(url: str) -> str:
    u = url.strip()
    if not u:
        return ""
    if u.startswith(("http://", "https://", "ftp://")):
        return u
    return "https://" + u


def download_with_aria2(url: str, outdir: Path, expected_md5: str, threads: int) -> tuple[bool, str]:
    name = os.path.basename(url.rstrip("/"))
    target = outdir / name
    if target.exists() and target.stat().st_size > 0 and expected_md5:
        if md5_file(target) == expected_md5:
            return True, f"skip_existing:md5_match:{name}"
    if have("aria2c"):
        cmd = [
            "aria2c", "-x", "8", "-s", "8", "-c", "--retry-wait=5", "--max-tries=5",
            "--allow-overwrite=true", "--auto-file-renaming=false",
            "-d", str(outdir), "-o", name, url,
        ]
    elif have("curl"):
        cmd = [
            "curl", "-fL", "--retry", "5", "--retry-delay", "5",
            "-o", str(target), url,
        ]
    elif have("wget"):
        cmd = ["wget", "-q", "--tries=5", "--continue", "-O", str(target), url]
    else:
        return False, "no_downloader_available"
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        return False, f"download_failed:{e.returncode}:{(e.stderr or '').strip()[:200]}"
    if not target.exists() or target.stat().st_size == 0:
        return False, "empty_after_download"
    if expected_md5:
        actual = md5_file(target)
        if actual != expected_md5:
            return False, f"md5_mismatch:expected={expected_md5}:got={actual}"
    return True, f"ok:{name}"


def download_run_ena(
    run: dict[str, Any], outdir: Path, threads: int,
) -> dict[str, Any]:
    """Download a single SRR via ENA HTTP."""
    run_acc = (run.get("run_accession") or "").strip()
    urls_raw: list[str] = run.get("fastq_urls") or []
    md5s: list[str] = run.get("fastq_md5") or []
    urls = [normalize_ena_url(u) for u in urls_raw if u.strip()]
    md5_map = {
        os.path.basename(u.rstrip("/")): (md5s[i] if i < len(md5s) else "")
        for i, u in enumerate(urls)
    }

    log: list[str] = []
    if not urls:
        return {"run_accession": run_acc, "status": "failed", "source": "ena", "log": ["no_ena_urls"]}

    all_ok = True
    for u in urls:
        name = os.path.basename(u.rstrip("/"))
        ok, msg = download_with_aria2(u, outdir, md5_map.get(name, ""), threads)
        log.append(msg)
        if not ok:
            all_ok = False

    status = "ok" if all_ok else "failed"
    if not all_ok:
        log.append("ena_partial_failure")
    return {"run_accession": run_acc, "status": status, "source": "ena", "log": log}


# ---------------------------------------------------------------------------
# SRA extraction (primary path for 10x data)
# ---------------------------------------------------------------------------

def extract_sra(
    run_acc: str,
    outdir: Path,
    threads: int,
    sra_cache_dir: str | None = None,
    temp_dir: str | None = None,
) -> dict[str, Any]:
    """prefetch (or use cached .sra) + fasterq-dump --include-technical + compress.

    Returns dict with keys: run_accession, status, source, log.
    """
    log: list[str] = []

    if not have("fasterq-dump"):
        return {"run_accession": run_acc, "status": "failed", "source": "sra",
                "log": ["sra_unavailable:fasterq-dump_missing"]}

    workdir = outdir / f"_sra_tmp_{run_acc}"
    workdir.mkdir(parents=True, exist_ok=True)

    try:
        # Step 1: Locate or download .sra file
        sra_path: Path | None = None

        # Check local cache first
        if sra_cache_dir:
            cached = Path(sra_cache_dir) / f"{run_acc}.sra"
            if cached.exists() and cached.stat().st_size > 0:
                sra_path = cached
                log.append(f"sra_cache_hit:{cached}")

        # If not cached, prefetch
        if sra_path is None:
            if not have("prefetch"):
                return {"run_accession": run_acc, "status": "failed", "source": "sra",
                        "log": log + ["sra_unavailable:prefetch_missing"]}
            try:
                subprocess.run(
                    ["prefetch", "--max-size", "1t", "--resume", "yes",
                     "--output-directory", str(workdir), run_acc],
                    check=True, capture_output=True, text=True,
                )
                log.append(f"prefetch_ok:{run_acc}")
            except subprocess.CalledProcessError as e:
                return {"run_accession": run_acc, "status": "failed", "source": "sra",
                        "log": log + [f"prefetch_failed:{e.returncode}:{(e.stderr or '').strip()[:200]}"]}

            sra_path = workdir / run_acc / f"{run_acc}.sra"
            if not sra_path.exists():
                alt = list(workdir.rglob(f"{run_acc}.sra"))
                sra_path = alt[0] if alt else None
            if sra_path is None:
                return {"run_accession": run_acc, "status": "failed", "source": "sra",
                        "log": log + [f"sra_not_found_after_prefetch:{run_acc}"]}

        # Step 2: fasterq-dump --include-technical --split-files
        fqd_args = [
            "fasterq-dump", "--split-files", "--include-technical",
            "--threads", str(threads),
            "--outdir", str(workdir),
        ]
        if temp_dir:
            fqd_args.extend(["--temp", temp_dir])
        fqd_args.append(str(sra_path))

        try:
            subprocess.run(fqd_args, check=True, capture_output=True, text=True)
            log.append(f"fasterq_dump_ok:{run_acc}")
        except subprocess.CalledProcessError as e:
            return {"run_accession": run_acc, "status": "failed", "source": "sra",
                    "log": log + [f"fasterq_dump_failed:{e.returncode}:{(e.stderr or '').strip()[:200]}"]}

        # Step 3: Compress and move to outdir
        compressor = "pigz" if have("pigz") else "gzip"
        produced = sorted(workdir.glob(f"{run_acc}*.fastq"))
        if not produced:
            return {"run_accession": run_acc, "status": "failed", "source": "sra",
                    "log": log + [f"no_fastq_after_fasterq_dump:{run_acc}"]}

        for fq in produced:
            try:
                if compressor == "pigz":
                    cmd = ["pigz", "-p", str(threads), "-f", str(fq)]
                else:
                    cmd = ["gzip", "-f", str(fq)]
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as e:
                return {"run_accession": run_acc, "status": "failed", "source": "sra",
                        "log": log + [f"gzip_failed:{fq.name}:{(e.stderr or '').strip()[:200]}"]}
            gz = fq.with_suffix(fq.suffix + ".gz")
            dest = outdir / gz.name
            shutil.move(str(gz), str(dest))
            log.append(f"sra_emitted:{dest.name}")

        # Clean up prefetched .sra if we downloaded it (not cached)
        if sra_cache_dir and sra_path.parent != Path(sra_cache_dir):
            pass  # workdir cleanup in finally handles this

        return {"run_accession": run_acc, "status": "ok", "source": "sra",
                "log": log}
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Unified per-run processor
# ---------------------------------------------------------------------------

def process_run(
    run: dict[str, Any],
    outdir: Path,
    threads: int,
    mode: str = "auto",
    sra_cache_dir: str | None = None,
    temp_dir: str | None = None,
) -> dict[str, Any]:
    """Download/extract one SRR.

    mode:
      "sra"  -- SRA extraction only (prefetch + fasterq-dump --include-technical)
      "ena"  -- ENA HTTP download only
      "auto" -- SRA first, ENA fallback if SRA fails
    """
    run_acc = (run.get("run_accession") or "").strip()

    if mode == "ena":
        return download_run_ena(run, outdir, threads)

    if mode in ("sra", "auto"):
        result = extract_sra(run_acc, outdir, threads, sra_cache_dir, temp_dir)

        if result["status"] == "ok":
            return result

        if mode == "auto":
            urls_raw: list[str] = run.get("fastq_urls") or []
            if urls_raw:
                print(f"  SRA failed for {run_acc}, trying ENA fallback...", flush=True)
                ena_result = download_run_ena(run, outdir, threads)
                if ena_result["status"] == "ok":
                    ena_result["log"] = result["log"] + ["sra_failed_trying_ena"] + ena_result["log"]
                    return ena_result

        return result

    # Should not reach here
    return {"run_accession": run_acc, "status": "failed", "source": "none",
            "log": [f"invalid_mode:{mode}"]}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--srx", required=True, help="Experiment accession (SRX...)")
    p.add_argument("--records-json", required=True,
                   help="study_srx_records.json from aggregate_study_manifest.py")
    p.add_argument("--outdir", required=True,
                   help="Output dir; FASTQs will land in <outdir>/<srx>/")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--mode", choices=["sra", "ena", "auto"], default="auto",
                   help="Download strategy: sra (primary), ena, auto (sra-first, ena-fallback)")
    p.add_argument("--sra-cache-dir", default="",
                   help="Directory with pre-existing .sra files (e.g. from a previous prefetch run)")
    p.add_argument("--temp-dir", default="",
                   help="Temp directory for fasterq-dump scratch (avoids /tmp space issues)")
    p.add_argument("--report", default="", help="Optional per-SRX JSON report path")
    # Accepted but ignored (--mode auto already falls back to ENA)
    p.add_argument("--allow-sra-fallback", action="store_true",
                   help="(ignored; use --mode auto)")
    args = p.parse_args(argv)

    with open(args.records_json, encoding="utf-8") as fh:
        records = json.load(fh)
    record = next((r for r in records if r.get("experiment_accession") == args.srx), None)
    if record is None:
        print(f"ERROR: SRX {args.srx} not found in {args.records_json}", file=sys.stderr)
        return 2

    outdir = Path(args.outdir) / args.srx
    outdir.mkdir(parents=True, exist_ok=True)

    sra_cache = args.sra_cache_dir or None
    temp_dir = args.temp_dir or None

    run_results: list[dict[str, Any]] = []
    for run in record.get("runs", []):
        t0 = time.time()
        r = process_run(
            run, outdir, args.threads,
            mode=args.mode,
            sra_cache_dir=sra_cache,
            temp_dir=temp_dir,
        )
        r["seconds"] = round(time.time() - t0, 1)
        run_results.append(r)
        print(f"  {args.srx}/{r['run_accession']}: {r['status']} ({r['source']}) {r['seconds']}s", flush=True)

    n_ok = sum(1 for r in run_results if r["status"] == "ok")
    n_fail = sum(1 for r in run_results if r["status"] != "ok")

    summary = {
        "experiment_accession": args.srx,
        "requested_study_id": record.get("requested_study_id", ""),
        "study_accession": record.get("study_accession", ""),
        "mode": args.mode,
        "n_runs": len(run_results),
        "n_ok": n_ok,
        "n_failed": n_fail,
        "outdir": str(outdir),
        "runs": run_results,
    }
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    print(f"SRX {args.srx}: {n_ok}/{len(run_results)} runs downloaded", flush=True)
    if n_fail == 0:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
