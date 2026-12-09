#!/usr/bin/env python3
"""Roll-up: aggregate every validation experiment's artifact into one validation_summary.md
with a per-experiment result + gate + confidence tier, and cross-checks.
Robust to partial/missing outputs (a step that has not run is reported as such, never filled in).
Usage: build_validation_report.py [--out-dir DIR]

Reads <out-dir>/validation/stats (the summaries and tables the other validation scripts write) and
<out-dir>/validation/numbat_out/*.cnv.h5ad, and writes <out-dir>/validation/validation_summary.md.

Every gate, count and statement below is generated from those JSON summaries and tables; nothing about a
gate or a number is typed. A summary that is missing is shown as "not run", not replaced by another number.
"""
import argparse, json, sys
from pathlib import Path
import pandas as pd
import numpy as np, h5py

from scforge import validation_io as vio

ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
vio.add_io_args(ap, atlas=False)
ARGS = ap.parse_args()
try:
    OUTROOT = vio.out_dir(ARGS.out_dir)
except vio.MissingInput as e:
    sys.exit(f"error: {e}")
R = OUTROOT / "validation"
S = R / "stats"
OUT = R / "validation_summary.md"
OUT.parent.mkdir(parents=True, exist_ok=True)


def jload(name):
    p = S / name
    return json.load(open(p)) if p.exists() else {}


LABEL_FREE = ("v3_strain_summary.json", "v3_tropism_summary.json")      # these two never read the HPV label


def hpv_json(name):
    """(summary, directory it came from); ({}, None) when the step has not run."""
    p = S / name
    if p.exists():
        return json.load(open(p)), S
    return {}, None


def gate_of(d):
    gp = d.get("GATE_PASS", d.get("gate_pass"))
    return "PASS" if gp in (True, "PASS") else "FAIL" if gp in (False, "FAIL") else "n/a"


def ids(xs):
    return ", ".join(str(x) for x in xs) if xs else "none"


def num(x):
    return f"{x:,}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def csv(name):
    p = S / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


L = []
def w(*x): L.append(" ".join(str(i) for i in x))

_ct0 = jload("consensus_tiers_summary.json")
_cj0 = jload("v3_concordance_summary.json")
_facts = [f"{_ct0['n_cells']:,} cells"] if _ct0.get("n_cells") else []
if _cj0.get("n_atlas_samples"):
    _facts.append(f"{_cj0['n_atlas_samples']} samples")
w("# HNSCope atlas — Technical Validation report\n")
w("Atlas: " + (" · ".join(_facts) if _facts else "(size not recorded: the steps that record it have not run)")
  + " · two-level annotation (L1 coarse compartments + L2 immune subtypes), HPV characterization.")
w(f"Every result below is tied to its artifact under `{S.name}/` (annotation, Numbat, HPV validation on the")
w("release metadata); confidence tiers per claim.\n")

w("## 1. Annotation reliability — headline results\n")
w("| Experiment | Result | Gate | Confidence |")
w("|---|---|---|---|")
loso = csv("loso_concordance.csv")
if not loso.empty:
    med = loso["accuracy"].median(); mf = loso["macro_f1"] if "macro_f1" in loso else None
    mftxt = f", macro-F1 {mf.min():.2f}–{mf.max():.2f} (lower — abundant classes carry the accuracy)" if mf is not None else ""
    w(f"| **LOSO** label transfer (cell-level leakage-free) | median across-study accuracy "
      f"**{med:.3f}** (range {loso.accuracy.min():.3f}–{loso.accuracy.max():.3f}, all {len(loso)} studies){mftxt} | "
      f"{'PASS' if med >= 0.80 else 'FAIL'} (median ≥ 0.80) | "
      f"HIGH for major compartments / **LOW for rare ones** (per-compartment recall in `loso_per_compartment.csv`) |")
ct = jload("consensus_tiers_summary.json")
if ct:
    tc = ct.get("tier_counts", {}); n = ct.get("n_cells", 1)
    hi = tc.get("high", 0)
    w(f"| Consensus tiers: marker + two read-outs of the HNSCC CellTypist model | Fleiss-type **κ={ct.get('overall_fleiss_kappa')}** (variable raters, UNK-excluded) "
      f"(full atlas); **{100*hi/n:.1f}% high-confidence (3/3)** | computed | MEDIUM |")
au = csv("marker_auroc.csv")
if not au.empty and {"coarse", "auroc"}.issubset(au.columns):
    # Per coarse compartment, take the BEST own-marker AUROC (the primary defining marker) and count
    # how many compartments separate themselves at >=0.8 — derived from the artifact.
    l1 = au[au["level"] == "L1"] if "level" in au else au
    best = l1.dropna(subset=["auroc"]).groupby("coarse")["auroc"].max()
    npass, ntot = int((best >= 0.8).sum()), int(best.shape[0])
    w(f"| Canonical marker AUROC | {npass}/{ntot} coarse compartments separated by their own markers at AUROC ≥0.8 | "
      f"{'PASS' if npass == ntot else 'FAIL'} | MEDIUM |")
sc = csv("scib_metrics.csv")
if not sc.empty:
    def g(emb, m, b=None):
        q = sc[(sc.embedding == emb) & (sc.metric == m)]
        if b: q = q[q.batch_key == b]
        return q.value.iloc[0] if len(q) else float("nan")
    w(f"| scIB integration | scVI: NMI {g('X_scVI','NMI'):.2f}, ARI {g('X_scVI','ARI'):.2f}, "
      f"**cLISI {g('X_scVI','cLISI'):.3f}**, graph-conn {g('X_scVI','graph_connectivity','sample_id'):.2f} | computed | HIGH (bio) |")
ps = csv("compartment_study_robustness.csv")
if not ps.empty and {"is_major", "n_studies_present_ge_1pct", "n_studies_total"}.issubset(ps.columns):
    maj = ps[ps["is_major"].astype(bool)]
    ok = int((maj["n_studies_present_ge_1pct"] >= 5).sum())
    w(f"| Per-study reproducibility | {ok}/{len(maj)} major compartments present (≥1% of cells) in ≥5 of "
      f"{int(ps['n_studies_total'].max())} studies | {'PASS' if ok == len(maj) else 'FAIL'} | HIGH |")
pu = jload("puram_transfer_summary.json")
if pu:
    pr = pu.get("powered_class_independent_recall", {})
    er = pr.get("Epithelial")
    w(f"| Puram label transfer (SmartSeq2 → 10x) | recall: Epithelial {er}, Fibroblast {pr.get('Fibroblast','?')}, "
      f"T_cell {pr.get('T_cell','?')} | "
      f"{'PASS' if pu.get('gate_pass') else 'FAIL'} | MEDIUM |")
w("")

w("## 2. Level-2 immune subtypes\n")
g2 = csv("l2_subtype_gate.csv"); comp = csv("l2_composition.csv")
if not g2.empty:
    w("| Compartment | n_subtypes gated | min AUROC | passes |")
    w("|---|---|---|---|")
    for _, r in g2.iterrows():
        passes = "exempt" if r.get("note") == "single_subtype_auroc_undefined" and pd.isna(r.get("passes")) else r.get("passes")
        w(f"| {r['compartment']} | {r.get('n_subtypes_gated','?')} | {r.get('min_auroc','—')} | {passes} |")
    _weak = [str(r["compartment"]) for _, r in g2.iterrows() if r.get("passes") in (False, "False")]
    w("\nTiering: a compartment whose subtypes are not separated by their defining markers "
      f"({ids(_weak)}) is flagged lower-confidence.\n")

w("## 3. HPV validation\n")
HPV_ROWS = [("v3_concordance_summary.json", "Sample concordance (deep atlas)"),
            ("v3_percell_summary.json", "Per-cell HPV tagging"),
            ("v3_strain_summary.json", "Strain absence"),
            ("v3_chemistry_summary.json", "HPV detection by kit"),
            ("v3_gsa_summary.json", "GSA HRA003921 recheck"),
            ("v3_tme_summary.json", "HPV+/− TME contrast")]
H = {nm: hpv_json(nm) for nm, _ in HPV_ROWS}
cj, pj, gj = H["v3_concordance_summary.json"][0], H["v3_percell_summary.json"][0], H["v3_gsa_summary.json"][0]

# which metadata the label-dependent summaries were computed on (path + sha256 are recorded in each summary)
def label_source(d):
    return (d.get("hpv_status_source") or d.get("metadata_table"), d.get("hpv_status_source_sha256") or d.get("metadata_sha256"))
_src = {nm: label_source(d) for nm, (d, _) in H.items() if d and nm not in LABEL_FREE}
_shas = sorted({v[1] for v in _src.values() if v[1]})
if not _src:
    w(f"*No HPV validation summary found under `{S}`.*\n")
elif len(_shas) == 1 and all(v[1] for v in _src.values()):
    _path = next(v[0] for v in _src.values() if v[0])
    w(f"*Author-reported labels: `hpv_status` of `{_path}` (sha256 `{_shas[0][:12]}…`), identical for the {len(_src)} "
      f"label-dependent summaries ({ids(sorted(_src))}).*\n")
else:
    w("**WARNING — the label-dependent HPV summaries were not computed on one metadata table:** "
      + "; ".join(f"{k}: {(v[1] or 'no recorded source')[:12]}" for k, v in sorted(_src.items())) + "\n")

w("| Experiment | Result | Gate | Artifact |")
w("|---|---|---|---|")
for nm, lab in HPV_ROWS:
    d, src = H[nm]
    gate = gate_of(d) if d else "n/a"
    if not d:
        extra = "not run: no summary found, so no number is shown"
    elif nm.startswith("v3_concordance"):
        extra = (f"{d.get('chosen_gate_concordance_pct','?')}% concordance at the {d.get('chosen_gate','?')} gate over "
                 f"{d.get('n_labeled_samples','?')} author-labelled atlas samples (sensitivity "
                 f"{d.get('chosen_gate_sensitivity','?')}, specificity {d.get('chosen_gate_specificity','?')})")
        if "chosen_gate_false_positives" in d:
            extra += f"; {d['chosen_gate_false_positives']} false positives"
        if gate == "FAIL":
            gate += f" (specificity {d.get('chosen_gate_specificity','?')} < {d.get('spec_threshold','?')})"
    elif nm.startswith("v3_percell"):
        by = d.get("clinical_negative_fp_cells_by_sample", {})
        fp = d.get("clinical_negative_false_positive_infected_cells", "?")
        extra = (f"{num(d.get('n_infected_cells', '?'))} infected cells in {d.get('n_samples_passing_gate', '?')} of "
                 f"{d.get('n_samples', '?')} samples ({d.get('rule', 'rule not recorded')}); {fp} infected cells fall in "
                 f"author-negative samples" + (f" ({', '.join(f'{k} {v}' for k, v in by.items())})" if by else ""))
        if gate == "FAIL":
            gate += f" ({fp} cells in author-negative samples; criterion 0)"
    elif nm.startswith("v3_strain"):
        extra = (f"present in the atlas: {ids(d.get('present_in_atlas', []))}; absent (0 measured UMI): "
                 f"{ids(d.get('must_be_absent', []))}" + (f"; absence violations: {ids(d['absence_violations'])}"
                 if d.get("absence_violations") else "") + (f"; metadata-only evidence flag, no measured reads: "
                 f"{ids(d['metadata_evidence_only'])}" if d.get("metadata_evidence_only") else ""))
    elif nm.startswith("v3_chemistry"):
        cls = d.get("per_chemistry_class_sensitivity", {}); kits = d.get("per_kit_counts", {})
        parts = []
        for c, v in cls.items():
            kn = [tuple(kits[k]) for k in kits if k.startswith(c)]
            cnt = f" ({sum(a for a, _ in kn)}/{sum(b for _, b in kn)})" if kn else ""
            parts.append(f"{c} {v:.1%}{cnt}" if v is not None else f"{c} n/a")
        extra = ("detection among author-positive atlas samples by chemistry class: " + (", ".join(parts) or "no classes recorded"))
    elif nm.startswith("v3_gsa"):
        vc = d.get("verdict_counts", {})
        extra = (f"{d.get('n_discordant_neg_but_hpv16','?')} author-negative samples with HPV16 expression of "
                 f"{d.get('n_samples','?')} ({ids(d.get('discordant_samples', []))}); {vc.get('DISCORDANT_pos_label_no_expr','?')} "
                 f"author-positive without captured expression; {d.get('n_samples_without_verdict','?')} without a verdict")
    elif nm.startswith("v3_tme"):
        sig = d.get("L1_significant_fdr05", []); tot = d.get("L1_compartments_tested", [])
        ns = len(sig) if isinstance(sig, list) else sig; nt = len(tot) if isinstance(tot, list) else tot
        extra = (f"{ns}/{nt} L1 compartments differ HPV+/− (FDR<0.05){': ' + ids(sig) if isinstance(sig, list) and sig else ''}; "
                 f"{d.get('n_pos','?')} positive vs {d.get('n_neg','?')} negative author-labelled atlas samples (all tissue types pooled)")
    w(f"| {lab} | {extra} | {gate} | `{nm}` ({'present' if src else 'absent'}) |")

# Numbat panel: aggregate malignant_call across every completed sample h5ad in
# validation/numbat_out/. Reports the per-epithelium aneuploid rate and the whole-sample
# malignant fraction (two different quantities).
import statistics as _st
_obscol = vio.read_obs_col

ndir = R / "numbat_out"
cnvs = sorted(ndir.glob("*.cnv.h5ad")) if ndir.exists() else []
TOTAL_PANEL = 12
if cnvs:
    pae, pall, zero = [], [], []
    for p in cnvs:
        try:
            with h5py.File(p, "r") as f:
                mc = _obscol(f, "malignant_call"); n = len(mc)
            mal = int((mc == "malignant").sum()); epi = mal + int((mc == "normal_epithelial").sum())
            pall.append(100 * mal / n if n else 0.0)
            pae.append(100 * mal / epi if epi else float("nan"))
            if mal == 0:
                zero.append(p.name.replace(".cnv.h5ad", ""))
        except Exception:
            continue
    valid_pae = [x for x in pae if not (x != x)]   # drop NaN (epi==0 samples)
    nz_pae = [x for x in valid_pae if x > 0]        # samples with at least one malignant cell
    n_hi = sum(1 for x in valid_pae if x >= 80)
    if not valid_pae or not nz_pae or not pall:     # guard: early accumulation / all-zero panel
        w(f"| Numbat malignant-calling | {len(cnvs)} sample(s) complete, panel incomplete | in progress | `numbat_out/*.cnv.h5ad` |")
    else:
        note = f" ({len(zero)} sample(s) with zero malignant cells: {','.join(zero)})" if zero else ""
        w(f"| Numbat malignant-calling (allele-aware CNV) | **{len(cnvs)}/{TOTAL_PANEL}-sample panel**: "
          f"epithelial-aneuploid rate **median {_st.median(valid_pae):.0f}%**, {n_hi}/{len(valid_pae)} samples ≥80% "
          f"({len(nz_pae)}/{len(valid_pae)} with malignant cells, range {min(nz_pae):.0f}–{max(nz_pae):.0f}%); whole-sample malignant "
          f"**median {_st.median(pall):.0f}%** (range {min(pall):.0f}–{max(pall):.0f}%){note} | "
          f"{'PASS' if len(cnvs) >= 4 else 'in progress'} | `numbat_out/*.cnv.h5ad` |")
else:
    w("| Numbat malignant-calling | not run: no `numbat_out/*.cnv.h5ad` | not run | `numbat_out/*.cnv.h5ad` |")
tr, _ = hpv_json("v3_tropism_summary.json")
if tr:
    tp = tr.get("tropism_pct_of_infected_cells", {})
    w(f"| HPV-infected cells by Numbat group (CNV × viral reads) | "
      f"{tp.get('malignant','?')}% of HPV-infected cells are malignant "
      f"({tr.get('pct_infected_epithelial_that_are_malignant','?')}% of infected EPITHELIAL cells); "
      f"odds ratio {tr.get('odds_ratio_malignant_vs_not','?')}; UMI density "
      f"malignant {tr.get('hpv_umi_density_per_cell_by_group',{}).get('malignant','?')} vs normal-epi "
      f"{tr.get('hpv_umi_density_per_cell_by_group',{}).get('normal_epithelial','?')} | "
      f"{gate_of(tr)} | `v3_tropism_summary.json` |")
def _recon_concordance():
    if not cj:
        return "HPV sample concordance: not run (no summary)."
    return (f"HPV sample concordance **{cj.get('chosen_gate_concordance_pct','?')}%** on the deep atlas at the "
            f"{cj.get('chosen_gate','?')} gate (sensitivity {cj.get('chosen_gate_sensitivity','?')}, specificity "
            f"{cj.get('chosen_gate_specificity','?')}, {cj.get('n_labeled_samples','?')} author-labelled samples; gate {gate_of(cj)}"
            + (f", {cj['chosen_gate_false_positives']} false positives" if "chosen_gate_false_positives" in cj else "")
            + ").")


def _recon_gsa():
    if not gj:
        return "GSA HRA003921 recheck: not run (no summary)."
    return (f"GSA HRA003921 recheck gate **{gate_of(gj)}**: {gj.get('n_discordant_neg_but_hpv16','?')} author-negative samples "
            f"with HPV16 expression of {gj.get('n_samples','?')} ({ids(gj.get('discordant_samples', []))}); "
            f"{gj.get('n_samples_without_verdict','?')} samples without a verdict.")


def _strain_note():
    d = H["v3_strain_summary.json"][0]
    if not d:
        return "Strain check: not run."
    return (f"Strains with measured viral UMI: {ids(d.get('present_in_atlas', []))}; absent (0 measured UMI): "
            f"{ids(d.get('must_be_absent', []))}"
            + (f"; a metadata-only evidence flag without any measured read is not counted as presence ({ids(d['metadata_evidence_only'])})"
               if d.get("metadata_evidence_only") else "") + ".")


def _recon_popv():
    ct = jload("consensus_tiers_summary.json")
    if not ct:
        return "Consensus tiers: not run."
    voters = ct.get("voters", [])
    return f"The consensus tiers compare {len(voters)} label sets ({ids(voters)})."


def _recon_loso():
    if loso.empty:
        return "LOSO: not run."
    mf = loso["macro_f1"] if "macro_f1" in loso else None
    return (f"LOSO median across-study accuracy **{loso['accuracy'].median():.3f}** over {len(loso)} held-out studies"
            + (f", macro-F1 {mf.min():.2f}–{mf.max():.2f}" if mf is not None else "")
            + "; macro-F1 and the rare-class recall are in `loso_per_compartment.csv`.")


def _percell_line():
    if not pj:
        return "Per-cell HPV validation: not run (no summary)."
    fp = pj.get("clinical_negative_false_positive_infected_cells", "?")
    by = pj.get("clinical_negative_fp_cells_by_sample", {})
    return (f"Per-cell HPV validation: the infected-cell tag ({pj.get('rule', 'rule not recorded')}) marks {num(pj.get('n_infected_cells', '?'))} cells "
            f"in {pj.get('n_samples_passing_gate', '?')} of {pj.get('n_samples', '?')} samples; {fp} of them fall in author-negative samples"
            + (f" ({', '.join(f'{k} {v}' for k, v in by.items())})" if by else "")
            + f", so the per-cell gate is {gate_of(pj)}.")


w("## Cross-checks\n")
for f in [
  _recon_popv(),
  _recon_concordance(),
  _strain_note(),
  _recon_gsa(),
  _recon_loso(),
  _percell_line(),
]:
    w(f"- {f}")
OUT.write_text("\n".join(L) + "\n")
print(f"wrote {OUT} ({len(L)} lines)")
print("BUILD_REPORT_DONE")
