"""
Step 05: Multi-method integration -- Harmony, scVI, scANVI.

Three complementary methods are run and their embeddings stored.
UMAP is computed from each embedding for visual comparison.

Outputs
-------
  data/    integrated.h5ad
  figures/ integration_umap_grid.pdf/png
           integration_umap_by_batch_per_method.pdf/png
           integration_training_curves.pdf/png
           integration_batch_mixing_density.pdf/png
  stats/   integration_scvi_training_log.csv
           integration_scanvi_training_log.csv
           integration_embedding_summary.csv
           integration_method_metadata.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from scforge.config import (
    BATCH_KEY,
    INTEGRATION_METHODS,
    N_PCS,
    RANDOM_SEED,
    SCVI_N_EPOCHS,
    SCVI_N_HIDDEN,
    SCVI_N_LATENT,
    SCVI_N_LAYERS,
    SCVI_ES_MIN_DELTA,
    SCVI_ES_PATIENCE,
    SCANVI_ES_MIN_DELTA,
    SCANVI_ES_PATIENCE,
    SCVI_CKPT_EVERY_N_EPOCHS,
    FIG_FULL_WIDTH_IN,
    FIG_1P5_COL_IN,
)
from scforge.figure_utils import (
    EXTENDED_PALETTE,
    despine,
    save_fig,
    save_json,
    save_stats,
    set_journal_style,
)
from scforge.utils import Timer, ensure_dirs, get_logger, get_software_versions, save_h5ad

LOG = get_logger("05_integrate")


# ============================================================================
# EMBEDDING DIMENSIONALITY SUMMARY (provenance / latent-health)
# ============================================================================
# embedding_summary must report the ACTUAL produced dimensionality (obsm shape)
# rather than the requested --n-latent arg: Harmony reports n_pcs corrected,
# scVI/scANVI report n_latent factors, and they can differ (e.g. a latent
# resumed from a model trained with a different n_latent, or a future scvi
# version). We also surface the EFFECTIVE latent dimensionality -- the number of
# dims whose per-dim std is above a near-zero threshold -- so a partially
# collapsed latent (posterior collapse / under-training) is visible instead of
# being indistinguishable from a healthy run.

# std below this is treated as a collapsed / inactive dimension.
LATENT_COLLAPSE_STD = 1e-2
# warn when fewer than this fraction of dims are effectively active.
LATENT_ACTIVE_FRACTION_WARN = 0.3


def _embedding_dim_summary(
    emb: np.ndarray,
    method: str,
    std_threshold: float = LATENT_COLLAPSE_STD,
) -> dict:
    """Summarize an integration embedding's ACTUAL dimensionality and latent health.

    Reports the real produced shape (not a requested arg), a dim-type label that
    disambiguates Harmony's corrected PCs from scVI/scANVI latent factors, and a
    per-dimension activity diagnostic (how many dims have near-zero variance).

    Returns a dict with: n_latent_dims (== emb.shape[1]), dim_type,
    n_effective_latent_dims, n_collapsed_latent_dims, active_dim_fraction.
    """
    arr = np.asarray(emb)
    n_dims = int(arr.shape[1]) if arr.ndim == 2 else 0
    dim_type = "pca_corrected" if method == "harmony" else "latent"

    if n_dims == 0:
        return {
            "n_latent_dims": n_dims,
            "dim_type": dim_type,
            "n_effective_latent_dims": 0,
            "n_collapsed_latent_dims": 0,
            "active_dim_fraction": 0.0,
        }

    per_dim_std = arr.std(axis=0)
    n_active = int((per_dim_std > std_threshold).sum())
    n_collapsed = n_dims - n_active
    active_fraction = round(n_active / n_dims, 3)

    if active_fraction < LATENT_ACTIVE_FRACTION_WARN:
        LOG.warning(
            f"{method}: only {n_active}/{n_dims} latent dims active "
            f"(std > {std_threshold:g}); active_dim_fraction={active_fraction} "
            f"< {LATENT_ACTIVE_FRACTION_WARN} -- suspected posterior collapse / "
            f"under-training."
        )

    return {
        "n_latent_dims": n_dims,
        "dim_type": dim_type,
        "n_effective_latent_dims": n_active,
        "n_collapsed_latent_dims": n_collapsed,
        "active_dim_fraction": active_fraction,
    }


# ============================================================================
# CHECKPOINT / METHOD-BOUNDARY RESUME
# ============================================================================
# INTEGRATE runs Harmony -> scVI -> scANVI in one process. scVI is the long pole
# (hours). A walltime kill or Nextflow retry would otherwise recompute everything
# from scratch. We persist each method's embedding (and the scVI model) to a
# STABLE checkpoint dir OUTSIDE the Nextflow work dir, so a resubmit reuses
# completed methods. This gives the resumability of a per-method process split
# without writing the 52 GB adata between methods.

# Per-npy provenance sidecar. See _save_latent / _load_latent.
def _npy_fingerprint_path(checkpoint_dir: str, key: str) -> Path:
    """Sidecar path holding the producing-run fingerprint for <key>.npy."""
    return Path(checkpoint_dir) / f"{key}.fingerprint.json"


def _save_latent(
    checkpoint_dir: str,
    key: str,
    arr: np.ndarray,
    fingerprint: dict | None = None,
) -> None:
    """Persist an embedding to the stable checkpoint dir as <key>.npy.

    When ``fingerprint`` is given, also write a per-npy provenance sidecar
    ``<key>.fingerprint.json`` beside the array. ``_load_latent`` recomputes the
    current fingerprint and refuses to reuse the cached npy unless the sidecar
    matches -- the same stale-reuse guard the scVI model checkpoint already has,
    extended to the Harmony / scANVI / scVI .npy method caches.
    """
    import json

    d = Path(checkpoint_dir)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{key}.npy.tmp"          # atomic: write tmp then rename
    with open(tmp, "wb") as fh:          # file handle: np.save won't append .npy
        np.save(fh, np.asarray(arr))
    tmp.replace(d / f"{key}.npy")
    if fingerprint is not None:
        sidecar = _npy_fingerprint_path(checkpoint_dir, key)
        tmp_fp = d / f".{key}.fingerprint.json.tmp"
        with open(tmp_fp, "w") as fh:
            json.dump(fingerprint, fh, indent=2, sort_keys=True)
        tmp_fp.replace(sidecar)


def _load_latent(
    checkpoint_dir: str,
    key: str,
    fingerprint: dict | None = None,
) -> np.ndarray | None:
    """Load an embedding from the checkpoint dir, or None if absent / stale.

    If ``fingerprint`` is given, the cached npy is reused ONLY when a sidecar
    fingerprint exists AND equals the current fingerprint. A missing sidecar (we
    cannot prove provenance) or a mismatch (the cache belongs to different
    inputs / HVG set / batch_key / n_latent) returns None so the caller
    recomputes -- preventing the silent stale-embedding poisoning of 06->10.
    With ``fingerprint=None`` only the existence of the file is checked.
    """
    import json

    p = Path(checkpoint_dir) / f"{key}.npy"
    if not p.exists():
        return None
    if fingerprint is not None:
        sidecar = _npy_fingerprint_path(checkpoint_dir, key)
        if not sidecar.exists():
            LOG.warning(
                f"  [stale-checkpoint] {key}.npy has NO provenance sidecar; "
                "cannot verify it belongs to the current inputs/params -- "
                "refusing silent reuse, will recompute."
            )
            return None
        try:
            stored = json.loads(sidecar.read_text())
        except (json.JSONDecodeError, OSError):
            stored = None
        if stored != fingerprint:
            LOG.warning(
                f"  [stale-checkpoint] {key}.npy fingerprint does NOT match "
                "current inputs/params; refusing silent stale reuse -- "
                "recomputing. Wipe the checkpoint dir to silence this on "
                "intentional re-runs."
            )
            return None
    return np.load(p)


# ---------------------------------------------------------------------------
# Checkpoint PROVENANCE fingerprint guard.
#
# The checkpoint dir is a FIXED path shared across all runs of a results-dir.
# Without a provenance guard, a re-run with a DIFFERENT input h5ad / HVG set /
# batch_key / n_latent silently reloads the stale scVI model (wrong n_cells or
# n_latent) and propagates that embedding into 06->10 as if freshly computed.
#
# We write a fingerprint manifest (manifest.json) next to the checkpoint on
# first compute and RECOMPUTE+COMPARE before any reuse. On mismatch we refuse to
# reuse the stale checkpoint and retrain (the embedding-identity fields are
# data+params+seed; code version is deliberately EXCLUDED so a benign figure-only
# code change does not invalidate a valid scVI checkpoint).
# ---------------------------------------------------------------------------

# Bump if the fingerprint schema/algorithm changes (forces re-fingerprint).
CHECKPOINT_FINGERPRINT_VERSION = 1
FINGERPRINT_FILENAME = "manifest.json"


def _checkpoint_fingerprint(
    adata: ad.AnnData,
    *,
    batch_key: str,
    n_latent: int,
    n_epochs: int,
) -> dict:
    """Compute the embedding-identity fingerprint of the scVI inputs/params.

    Captures data identity (n_obs, n_vars, HVG count, obs_names hash, batch-value
    hash, a cheap hash of the HVG count-matrix shape+dtype+a sample of values) and
    the scVI params (batch_key, n_latent, n_epochs, RANDOM_SEED). Deterministic for
    identical inputs; changes if ANY identity-bearing input changes. Cheap: a few
    sha1 passes over joined strings + a sampled X slice (ms even at 1.86M cells).
    """
    import hashlib
    import scipy.sparse as _sp

    obs_names_sha1 = hashlib.sha1(
        "\x1f".join(map(str, adata.obs_names)).encode("utf-8")
    ).hexdigest()

    if batch_key in adata.obs.columns:
        batch_vals_sha1 = hashlib.sha1(
            "\x1f".join(map(str, adata.obs[batch_key].astype(str).to_numpy())).encode("utf-8")
        ).hexdigest()
    else:
        batch_vals_sha1 = "NA"

    hvg_mask = adata.var.get(
        "highly_variable", pd.Series(True, index=adata.var_names)
    ).to_numpy().astype(bool)
    hvg_count = int(hvg_mask.sum())
    hvg_names_sha1 = hashlib.sha1(
        "\x1f".join(map(str, adata.var_names[hvg_mask])).encode("utf-8")
    ).hexdigest()

    # Cheap hash of the HVG count-matrix: shape + dtype + a deterministic sample
    # of values (avoids materializing the whole matrix). Use the counts layer if
    # present (that is what scVI actually consumes), else X.
    counts_layer = "counts" if "counts" in adata.layers else (
        "decontaminated" if "decontaminated" in adata.layers else None)
    src = adata.layers[counts_layer] if counts_layer else adata.X
    Xhvg = src[:, hvg_mask]
    n_obs = int(adata.n_obs)
    n_vars = int(adata.n_vars)
    h = hashlib.sha1()
    h.update(str(Xhvg.shape).encode())
    h.update(str(getattr(Xhvg, "dtype", "")).encode())
    if _sp.issparse(Xhvg):
        csr = Xhvg.tocsr()
        # Deterministic sample of nnz values + the structure size.
        data = csr.data
        h.update(str(csr.nnz).encode())
        if data.size:
            step = max(1, data.size // 256)
            sample = np.asarray(data[::step]).ravel()
            h.update(np.ascontiguousarray(sample).tobytes())
            h.update(str(round(float(data.sum()), 4)).encode())
    else:
        arr = np.asarray(Xhvg)
        flat = arr.ravel()
        if flat.size:
            step = max(1, flat.size // 256)
            sample = flat[::step]
            h.update(np.ascontiguousarray(sample).tobytes())
            h.update(str(round(float(arr.sum()), 4)).encode())
    x_sha1 = h.hexdigest()

    return {
        "fingerprint_version": CHECKPOINT_FINGERPRINT_VERSION,
        "n_obs": n_obs,
        "n_vars": n_vars,
        "hvg_count": hvg_count,
        "hvg_names_sha1": hvg_names_sha1,
        "obs_names_sha1": obs_names_sha1,
        "batch_key": str(batch_key),
        "batch_values_sha1": batch_vals_sha1,
        "n_latent": int(n_latent),
        "n_epochs": int(n_epochs),
        "n_pcs": int(N_PCS),
        "seed": int(RANDOM_SEED),
        "x_sha1": x_sha1,
    }


def _write_fingerprint(checkpoint_dir: str, fingerprint: dict) -> None:
    """Atomically persist the fingerprint manifest next to the checkpoint."""
    import json

    d = Path(checkpoint_dir)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{FINGERPRINT_FILENAME}.tmp"
    with open(tmp, "w") as fh:
        json.dump(fingerprint, fh, indent=2, sort_keys=True)
    tmp.replace(d / FINGERPRINT_FILENAME)


def _read_fingerprint(checkpoint_dir: str) -> dict | None:
    """Load the fingerprint manifest, or None if absent/unreadable."""
    import json

    p = Path(checkpoint_dir) / FINGERPRINT_FILENAME
    if not p.exists():
        return None
    try:
        with open(p) as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None


def _fingerprint_matches(checkpoint_dir: str, current: dict) -> bool:
    """True iff a stored manifest exists and equals the current fingerprint.

    A missing manifest is treated as NO match (cannot prove provenance -> do not
    trust the checkpoint). This is the guard that prevents silent stale reuse.
    """
    stored = _read_fingerprint(checkpoint_dir)
    if stored is None:
        return False
    return stored == current


def integrate_or_resume(
    key: str,
    checkpoint_dir: str | None,
    compute_fn,
    fingerprint: dict | None = None,
):
    """Return (embedding, resumed). Load <key> from checkpoint if present AND its
    provenance fingerprint matches, else compute via compute_fn() and persist it
    (with the fingerprint sidecar). resumed=True means recompute was skipped.

    The ``fingerprint`` guard makes the .npy method caches honour the
    same stale-reuse protection as the scVI model checkpoint: a rerun on the same
    persistent checkpoint dir with different inputs / HVG silently reloading a
    stale embedding is rejected instead of poisoning 06->10."""
    if checkpoint_dir:
        cached = _load_latent(checkpoint_dir, key, fingerprint=fingerprint)
        if cached is not None:
            LOG.info(f"  [resume] loaded {key} from checkpoint {cached.shape}; skipping recompute")
            return cached, True
    emb = compute_fn()
    if checkpoint_dir:
        _save_latent(checkpoint_dir, key, emb, fingerprint=fingerprint)
    return emb, False


# ============================================================================
# HARMONY
# ============================================================================

def run_harmony(
    adata: ad.AnnData,
    batch_key: str = BATCH_KEY,
    n_pcs: int = N_PCS,
) -> np.ndarray:
    """Run Harmony on PCA embedding. Returns corrected embedding."""
    try:
        import harmonypy as hm
    except ImportError:
        LOG.error("harmonypy not installed. Run: pip install harmonypy")
        raise

    if "X_pca" not in adata.obsm:
        LOG.warning("X_pca not found; computing PCA for Harmony")
        sc.pp.pca(adata, n_comps=n_pcs, random_state=RANDOM_SEED)

    LOG.info("  Running Harmony (CPU)...")
    meta = adata.obs[[batch_key]].copy()
    # Force Harmony onto CPU: harmonypy's torch path GPU-OOMs in moe_correct_ridge
    # at cohort scale (1.86M cells needs >16 GB VRAM). Harmony is cheap on CPU and
    # does NOT need the GPU — only scVI does (which streams minibatches). This keeps
    # INTEGRATE runnable on any GPU node without a VRAM ceiling for Harmony.
    ho = hm.run_harmony(
        adata.obsm["X_pca"][:, :n_pcs],
        meta,
        vars_use=[batch_key],
        max_iter_harmony=30,
        random_state=RANDOM_SEED,
        verbose=False,
        device="cpu",
    )
    embedding = ho.Z_corr  # Z_corr is (n_cells, n_pcs) — correct obsm orientation
    LOG.info(f"  Harmony done. Embedding shape: {embedding.shape}")
    return embedding


# ============================================================================
# scVI
# ============================================================================

def run_scvi(
    adata: ad.AnnData,
    batch_key: str = BATCH_KEY,
    n_latent: int = SCVI_N_LATENT,
    n_layers: int = SCVI_N_LAYERS,
    n_hidden: int = SCVI_N_HIDDEN,
    n_epochs: int = SCVI_N_EPOCHS,
    checkpoint_dir: str | None = None,
    es_min_delta: float = SCVI_ES_MIN_DELTA,
    es_patience: int = SCVI_ES_PATIENCE,
) -> tuple[np.ndarray, list[dict], object]:
    """Train scVI and return (latent_embedding, training_log, model).

    If ``checkpoint_dir`` is given and a fully-saved model lives at
    ``<checkpoint_dir>/scvi_model``, the model is reloaded and training is
    skipped (method-boundary resume). During training, periodic full-model
    snapshots are written under ``<checkpoint_dir>/scvi_ckpt`` (walltime
    insurance), and the converged model is saved to ``scvi_model`` on success.
    """
    try:
        import scvi as scvi_pkg
    except ImportError:
        LOG.error("scvi-tools not installed. Run: pip install scvi-tools")
        raise

    LOG.info("  Setting up scVI (HVG raw counts only)...")
    # Build a LIGHTWEIGHT AnnData with ONLY the HVG raw counts + the obs columns
    # scVI needs. A full adata.copy() duplicates X + layers['counts'] + .raw + the
    # just-added embeddings (~80-150 GB at 1.86M cells) -> host-RAM OOM (exit 137)
    # in setup. scVI only needs the HVG counts (1.86M x ~3k, sparse ~ a few GB).
    import scipy.sparse as _sp
    counts_layer = "counts" if "counts" in adata.layers else (
        "decontaminated" if "decontaminated" in adata.layers else None)
    src = adata.layers[counts_layer] if counts_layer else adata.X
    hvg_mask = adata.var.get(
        "highly_variable", pd.Series(True, index=adata.var_names)
    ).to_numpy().astype(bool)   # object-dtype "True"/"False" would mis-select cols
    continuous_cov = [c for c in ["pct_counts_mt"] if c in adata.obs.columns]
    Xhvg = src[:, hvg_mask]
    Xhvg = Xhvg.copy() if _sp.issparse(Xhvg) else np.asarray(Xhvg)
    scvi_adata = ad.AnnData(
        X=Xhvg,
        obs=adata.obs[[batch_key] + continuous_cov].copy(),
        var=adata.var.loc[hvg_mask, []].copy(),
    )
    scvi_adata.obs_names = adata.obs_names

    # Provenance guard: recompute the fingerprint of the CURRENT inputs/params
    # and only resume from a stale checkpoint if it MATCHES the manifest written
    # when that checkpoint was produced. A mismatch (or missing manifest) means the
    # checkpoint belongs to a different input h5ad / HVG set / batch_key / n_latent
    # and would silently poison 06->10 -- so we refuse to reuse it and retrain.
    fingerprint = _checkpoint_fingerprint(
        adata, batch_key=batch_key, n_latent=n_latent, n_epochs=n_epochs)

    # Method-boundary resume: a completed model means scVI already finished on a
    # prior (killed/retried) run -- reload it and skip the multi-hour training.
    model_dir = str(Path(checkpoint_dir) / "scvi_model") if checkpoint_dir else None
    if model_dir and Path(model_dir).exists():
        stored = _read_fingerprint(checkpoint_dir)
        if stored is not None:
            # A manifest exists -> we can verify full provenance.
            if stored == fingerprint:
                LOG.info(f"  [resume] fingerprint matches; loading completed scVI model from {model_dir}; skipping training")
                model = scvi_pkg.model.SCVI.load(model_dir, adata=scvi_adata)
                latent = model.get_latent_representation()
                LOG.info(f"  scVI resumed. Latent shape: {latent.shape}")
                return latent, [], model
            _key_fields = ("n_obs", "hvg_count", "batch_key", "n_latent")
            _stored_brief = {k: stored.get(k) for k in _key_fields}
            _cur_brief = {k: fingerprint.get(k) for k in _key_fields}
            LOG.warning(
                "  [stale-checkpoint] scVI checkpoint at "
                f"{model_dir} does NOT match current inputs/params "
                f"(stored={_stored_brief}; current={_cur_brief}). "
                "Refusing silent stale reuse; RETRAINING scVI. Wipe the checkpoint dir "
                "to avoid this warning on intentional re-runs."
            )
        else:
            # Checkpoint with NO provenance manifest. We cannot
            # fully verify identity, so fall back to a DEFENSIVE shape check: load
            # the model and accept the resume ONLY if the produced latent matches
            # the CURRENT n_obs and n_latent (catches the worst stale case -- a
            # checkpoint trained on a different cohort size / latent dim). On a
            # shape mismatch we refuse the stale reuse and retrain.
            LOG.warning(
                f"  [unversioned-checkpoint] scVI checkpoint at {model_dir} has NO "
                "provenance manifest; falling back to a defensive shape check. "
                "A manifest will be written after this run."
            )
            model = scvi_pkg.model.SCVI.load(model_dir, adata=scvi_adata)
            latent = model.get_latent_representation()
            if latent.shape[0] == adata.n_obs and latent.shape[1] == n_latent:
                LOG.info(f"  [resume] unversioned checkpoint shape OK {latent.shape}; skipping training")
                # Back-fill a manifest so subsequent resumes are fully verified.
                try:
                    _write_fingerprint(checkpoint_dir, fingerprint)
                except Exception as e:  # pragma: no cover
                    LOG.warning(f"  Could not back-fill checkpoint manifest: {e}")
                return latent, [], model
            LOG.warning(
                f"  [stale-checkpoint] unversioned scVI checkpoint latent shape {latent.shape} "
                f"does NOT match current (n_obs={adata.n_obs}, n_latent={n_latent}); "
                "refusing silent stale reuse; RETRAINING scVI."
            )

    scvi_pkg.model.SCVI.setup_anndata(
        scvi_adata,
        layer=None,  # uses X
        batch_key=batch_key,
        continuous_covariate_keys=continuous_cov if continuous_cov else None,
    )

    model = scvi_pkg.model.SCVI(
        scvi_adata,
        n_latent=n_latent,
        n_layers=n_layers,
        n_hidden=n_hidden,
    )

    LOG.info(f"  Training scVI ({n_epochs} max epochs, early stopping)...")
    training_log: list[dict] = []

    # LogCallback MUST subclass lightning's Callback so it inherits all hook
    # no-ops (incl. on_exception); a plain object makes Lightning crash when it
    # invokes a hook the object lacks. Use on_train_epoch_end (Lightning >=2.0;
    # on_epoch_end was removed).
    try:
        from lightning.pytorch.callbacks import Callback as _LightningCallback
    except ImportError:
        _LightningCallback = None

    if _LightningCallback is not None:
        class LogCallback(_LightningCallback):
            def on_train_epoch_end(self, trainer, pl_module):
                metrics = trainer.logged_metrics
                training_log.append({
                    "epoch": trainer.current_epoch,
                    "elbo_train": float(metrics.get("elbo_train", np.nan)),
                    "elbo_validation": float(metrics.get("elbo_validation", np.nan)),
                    "reconstruction_loss_train": float(metrics.get("reconstruction_loss_train", np.nan)),
                    "kl_local_train": float(metrics.get("kl_local_train", np.nan)),
                })

        callbacks = [LogCallback()]
    else:
        callbacks = []

    # Periodic full-model snapshots during training (walltime insurance). scvi's
    # SaveCheckpoint subclasses Lightning's ModelCheckpoint but saves the FULL
    # model so it is reloadable as a scvi model. Best-effort: never let a missing
    # callback abort training.
    if checkpoint_dir:
        try:
            from scvi.train import SaveCheckpoint
            callbacks.append(SaveCheckpoint(
                dirpath=str(Path(checkpoint_dir) / "scvi_ckpt"),
                monitor="elbo_validation",
                load_best_on_end=True,
            ))
        except Exception as e:  # pragma: no cover - depends on scvi internals
            LOG.warning(f"  SaveCheckpoint unavailable ({e}); training without snapshots")

    # early_stopping_min_delta: the default 0.0 makes early stopping un-fireable
    # at cohort scale (any sub-nat val-ELBO wiggle resets patience).
    model.train(
        max_epochs=n_epochs,
        train_size=0.9,
        early_stopping=True,
        early_stopping_monitor="elbo_validation",
        early_stopping_min_delta=es_min_delta,
        early_stopping_patience=es_patience,
        plan_kwargs={"lr": 1e-3},
        callbacks=callbacks if callbacks else None,
    )

    # Persist the converged model for method-boundary resume (so a later kill in
    # scANVI/UMAP/figures does NOT retrain scVI).
    if model_dir:
        try:
            model.save(model_dir, overwrite=True)
            # Record the provenance fingerprint NEXT TO the saved model so a
            # later resume can verify the checkpoint belongs to these inputs/params.
            _write_fingerprint(checkpoint_dir, fingerprint)
            LOG.info(f"  scVI model checkpointed to {model_dir} (+ provenance manifest)")
        except Exception as e:  # pragma: no cover
            LOG.warning(f"  Could not save scVI model checkpoint: {e}")

    latent = model.get_latent_representation()
    LOG.info(f"  scVI done. Latent shape: {latent.shape}")
    return latent, training_log, model


# ============================================================================
# scANVI
# ============================================================================

def run_scanvi(
    adata: ad.AnnData,
    scvi_model,
    initial_labels_key: str = "celltypist_coarse",
    n_epochs: int = 100,
) -> tuple[np.ndarray, list[dict]]:
    """Train scANVI from an existing scVI model."""
    try:
        import scvi as scvi_pkg
    except ImportError:
        raise

    LOG.info("  Training scANVI from scVI model...")
    training_log: list[dict] = []

    # Use coarse cell type labels if available; else all "Unknown"
    labels_key = initial_labels_key if initial_labels_key in adata.obs.columns else None

    # The scVI model was set up on a lightweight AnnData (HVG counts, batch, pct_counts_mt): the label column
    # is added to a copy of it, which is the object scANVI is set up on.
    light = scvi_model.adata.copy()
    if labels_key is not None:
        light.obs[labels_key] = adata.obs.loc[light.obs_names, labels_key].astype(str).to_numpy()
    scanvi_model = scvi_pkg.model.SCANVI.from_scvi_model(
        scvi_model,
        unlabeled_category="Unknown",
        labels_key=labels_key,
        adata=light,
    )

    scanvi_model.train(
        max_epochs=n_epochs,
        train_size=0.9,
        early_stopping=True,
        early_stopping_monitor="elbo_validation",
        early_stopping_min_delta=SCANVI_ES_MIN_DELTA,
        early_stopping_patience=SCANVI_ES_PATIENCE,
    )

    latent = scanvi_model.get_latent_representation()
    elbo = (getattr(scanvi_model, "history", None) or {}).get("elbo_validation")
    if elbo is not None:                      # a one-column DataFrame, one row per epoch
        for i, v in enumerate(np.asarray(elbo, dtype=float).ravel()):
            training_log.append({"epoch": i, "elbo_validation": float(v)})
    LOG.info(f"  scANVI done. Latent shape: {latent.shape}")
    return latent, training_log


# ============================================================================
# UMAP COMPUTATION
# ============================================================================

# UMAP is VISUALIZATION-only (06/07 use the embeddings X_pca/X_harmony/X_scVI, not
# X_umap_*). pynndescent SEGFAULTS computing kNN/UMAP over the full ~1.86M-cell cohort
# (a C-level crash that bypasses try/except), and adata.copy() would OOM. So compute
# the viz UMAP on a representative subsample and store it full-size (NaN for the rest).
UMAP_MAX_CELLS = 200_000


def compute_umap(
    adata: ad.AnnData,
    embedding_key: str,
    umap_key: str,
    n_neighbors: int = 30,
    max_cells: int = UMAP_MAX_CELLS,
) -> ad.AnnData:
    """Compute a visualization UMAP from an obsm embedding (subsampled at scale)."""
    n = adata.n_obs
    if n > max_cells:
        rng = np.random.default_rng(RANDOM_SEED)
        idx = np.sort(rng.choice(n, size=max_cells, replace=False))
        LOG.info(f"  UMAP from {embedding_key}: {max_cells:,}-cell subsample of {n:,} "
                 "(full-cohort pynndescent segfaults).")
    else:
        idx = np.arange(n)
        LOG.info(f"  Computing UMAP from {embedding_key}...")
    tmp = ad.AnnData(obs=pd.DataFrame(index=[str(i) for i in range(len(idx))]))
    tmp.obsm[embedding_key] = np.asarray(adata.obsm[embedding_key])[idx]
    sc.pp.neighbors(tmp, use_rep=embedding_key, n_neighbors=n_neighbors,
                    random_state=RANDOM_SEED)
    sc.tl.umap(tmp, random_state=RANDOM_SEED)
    full = np.full((n, 2), np.nan, dtype="float32")
    full[idx] = tmp.obsm["X_umap"]
    adata.obsm[umap_key] = full
    return adata


# ============================================================================
# FIGURES
# ============================================================================

def fig_umap_grid(adata: ad.AnnData, methods: list[str], results_dir: Path) -> None:
    """4-col x 2-row: each method x (colored by batch, colored by phase/cluster)."""
    set_journal_style()
    umap_keys = {
        "unintegrated": "X_umap_unintegrated",
        "harmony": "X_umap_harmony",
        "scVI": "X_umap_scVI",
        "scANVI": "X_umap_scANVI",
    }
    available = ["unintegrated"] + [m for m in methods if m in ["harmony", "scVI", "scANVI"]]
    available = [m for m in available if umap_keys.get(m) in adata.obsm]

    n_methods = len(available)
    color_by = [
        ("sample_id", "Sample (batch)"),
        ("phase", "Cell cycle phase"),
    ]
    n_rows = len(color_by)

    fig, axes = plt.subplots(n_rows, n_methods,
                             figsize=(n_methods * FIG_1P5_COL_IN, n_rows * 2.2))
    if n_methods == 1:
        axes = axes.reshape(n_rows, 1)

    for col, method in enumerate(available):
        umap = adata.obsm[umap_keys[method]]
        for row, (obs_key, obs_label) in enumerate(color_by):
            ax = axes[row, col]
            if obs_key in adata.obs.columns:
                cats = adata.obs[obs_key].astype("category")
                unique_cats = list(cats.cat.categories)
                palette = {c: EXTENDED_PALETTE[i % len(EXTENDED_PALETTE)]
                           for i, c in enumerate(unique_cats)}
                colors = cats.map(palette).values
            else:
                colors = "#C0C0C0"
            ax.scatter(umap[:, 0], umap[:, 1], c=colors, s=0.3, alpha=0.4, rasterized=True)
            if row == 0:
                ax.set_title(method, fontsize=7)
            if col == 0:
                ax.set_ylabel(obs_label, fontsize=6)
            ax.set_xlabel("UMAP1", fontsize=5); ax.tick_params(labelsize=4)
            despine(ax)

    fig.suptitle("Integration comparison (colored by batch / cell cycle)", fontsize=8, y=1.01)
    plt.tight_layout()
    save_fig(fig, results_dir, "integration_umap_grid")


def fig_umap_by_batch(adata: ad.AnnData, methods: list[str], results_dir: Path) -> None:
    """Per-method UMAP split into small multiples -- one panel per batch."""
    set_journal_style()
    if "sample_id" not in adata.obs.columns:
        return
    samples = list(adata.obs["sample_id"].unique())[:30]  # cap at 30 for readability
    umap_keys = {"harmony": "X_umap_harmony", "scVI": "X_umap_scVI", "scANVI": "X_umap_scANVI"}
    available_methods = [m for m in methods if umap_keys.get(m) in adata.obsm]

    for method in available_methods:
        umap = adata.obsm[umap_keys[method]]
        n = len(samples)
        ncols = min(8, n)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(ncols * 1.2, nrows * 1.2))
        axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

        for ax, sample in zip(axes_flat, samples):
            mask = adata.obs["sample_id"] == sample
            ax.scatter(umap[:, 0], umap[:, 1], s=0.1, alpha=0.1, color="#D0D0D0", rasterized=True)
            ax.scatter(umap[mask, 0], umap[mask, 1], s=0.3, alpha=0.6, color="#E15759", rasterized=True)
            ax.set_title(sample[:12], fontsize=4)
            ax.set_xticks([]); ax.set_yticks([])
            despine(ax)

        for ax in axes_flat[n:]:
            ax.set_visible(False)

        fig.suptitle(f"{method}: per-sample distribution on UMAP", fontsize=7)
        plt.tight_layout()
        save_fig(fig, results_dir, f"integration_umap_by_batch_{method}")


def fig_training_curves(
    scvi_log: list[dict],
    scanvi_log: list[dict],
    results_dir: Path,
) -> None:
    set_journal_style()
    has_scvi = len(scvi_log) > 0
    has_scanvi = len(scanvi_log) > 0
    n_panels = int(has_scvi) + int(has_scanvi)
    if n_panels == 0:
        return

    fig, axes = plt.subplots(1, n_panels, figsize=(n_panels * FIG_1P5_COL_IN, 2.0))
    if n_panels == 1:
        axes = [axes]

    panel = 0
    for log_data, method_name in [(scvi_log, "scVI"), (scanvi_log, "scANVI")]:
        if not log_data:
            continue
        df = pd.DataFrame(log_data)
        ax = axes[panel]
        if "elbo_train" in df.columns:
            ax.plot(df["epoch"], df["elbo_train"], color="#4E79A7", lw=1.0, label="Train")
        if "elbo_validation" in df.columns:
            ax.plot(df["epoch"], df["elbo_validation"], color="#E15759", lw=1.0, label="Val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("ELBO")
        ax.set_title(f"{method_name} training", fontsize=7)
        ax.legend(frameon=False, fontsize=5)
        despine(ax)
        panel += 1

    plt.tight_layout()
    save_fig(fig, results_dir, "integration_training_curves")


def fig_batch_mixing_density(adata: ad.AnnData, methods: list[str], results_dir: Path) -> None:
    """KDE of batch distributions on UMAP for each method."""
    set_journal_style()
    umap_keys = {"harmony": "X_umap_harmony", "scVI": "X_umap_scVI", "scANVI": "X_umap_scANVI"}
    available = [m for m in methods if umap_keys.get(m) in adata.obsm]
    if not available or "sample_id" not in adata.obs.columns:
        return

    samples = list(adata.obs["sample_id"].unique())[:10]  # top 10 for density
    n_methods = len(available)
    fig, axes = plt.subplots(1, n_methods, figsize=(n_methods * FIG_1P5_COL_IN, 2.2))
    if n_methods == 1:
        axes = [axes]

    from scipy.stats import gaussian_kde

    for ax, method in zip(axes, available):
        umap_all = np.asarray(adata.obsm[umap_keys[method]], dtype=float)
        umap = umap_all[np.isfinite(umap_all).all(axis=1)]            # the cohort UMAP is NaN outside its subsample
        if umap.shape[0] < 10:
            continue
        ax.scatter(umap[:, 0], umap[:, 1], s=0.1, alpha=0.1, color="#D0D0D0", rasterized=True)
        finite = np.isfinite(umap_all).all(axis=1)
        for i, sample in enumerate(samples[:8]):
            mask = (adata.obs["sample_id"].values == sample) & finite
            pts = umap_all[mask]
            if pts.shape[0] < 10:
                continue
            try:
                kde = gaussian_kde(pts.T, bw_method=0.3)
                xmin, xmax = umap[:, 0].min(), umap[:, 0].max()
                ymin, ymax = umap[:, 1].min(), umap[:, 1].max()
                xx, yy = np.mgrid[xmin:xmax:60j, ymin:ymax:60j]
                zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
                ax.contour(xx, yy, zz, levels=3,
                           colors=[EXTENDED_PALETTE[i % len(EXTENDED_PALETTE)]],
                           alpha=0.7, linewidths=0.5)
            except Exception:
                pass
        ax.set_title(f"{method} batch mixing", fontsize=7)
        ax.set_xlabel("UMAP1", fontsize=5)
        if ax == axes[0]:
            ax.set_ylabel("UMAP2", fontsize=5)
        despine(ax)

    plt.tight_layout()
    save_fig(fig, results_dir, "integration_batch_mixing_density")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-method integration")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--methods", default=",".join(INTEGRATION_METHODS))
    parser.add_argument("--batch-key", default=BATCH_KEY)
    parser.add_argument("--n-latent", type=int, default=SCVI_N_LATENT)
    parser.add_argument("--n-epochs", type=int, default=SCVI_N_EPOCHS)
    parser.add_argument("--results-dir", default=".")
    parser.add_argument(
        "--checkpoint-dir", default=None,
        help="Stable dir (OUTSIDE the Nextflow work dir) for method-boundary "
             "resume. If set, completed Harmony/scVI/scANVI embeddings + the "
             "scVI model are persisted and reused on restart.",
    )
    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(",")]
    results_dir = Path(args.results_dir)
    ensure_dirs(results_dir / "figures", results_dir / "stats")

    ckpt = args.checkpoint_dir or None
    if ckpt:
        ensure_dirs(Path(ckpt))
        LOG.info(f"  Checkpoint dir (method-boundary resume): {ckpt}")

    LOG.info(f"=== Step 05: Integration ({', '.join(methods)}) ===")
    adata = sc.read_h5ad(args.input)
    LOG.info(f"  Input: {adata.n_obs:,} cells")

    embedding_summary = []
    scvi_log, scanvi_log = [], []
    scvi_model = None

    # A single provenance fingerprint of the CURRENT inputs/params,
    # threaded through every .npy method cache (Harmony / scVI / scANVI) so a
    # rerun on the same persistent checkpoint dir with different inputs / HVG
    # rejects the stale embeddings instead of silently reloading them into
    # 06->10. Same identity fields as the scVI model-checkpoint guard.
    ckpt_fingerprint = _checkpoint_fingerprint(
        adata,
        batch_key=args.batch_key,
        n_latent=args.n_latent,
        n_epochs=args.n_epochs,
    )

    # Unintegrated UMAP (from PCA)
    if "X_pca" in adata.obsm:
        LOG.info("Computing unintegrated UMAP baseline...")
        adata = compute_umap(adata, "X_pca", "X_umap_unintegrated")

    # ------------------------------------------------------------------
    # Harmony
    # ------------------------------------------------------------------
    if "harmony" in methods:
        with Timer("Harmony", LOG) as t:
            harmony_emb, _ = integrate_or_resume(
                "X_harmony", ckpt,
                lambda: run_harmony(adata, batch_key=args.batch_key),
                fingerprint=ckpt_fingerprint,
            )
        adata.obsm["X_harmony"] = harmony_emb
        adata = compute_umap(adata, "X_harmony", "X_umap_harmony")
        embedding_summary.append({
            "method": "harmony",
            **_embedding_dim_summary(harmony_emb, "harmony"),
            "training_time_seconds": round(t.elapsed, 1),
            "n_epochs": "N/A",
        })

    # ------------------------------------------------------------------
    # scVI
    # ------------------------------------------------------------------
    if "scVI" in methods:
        with Timer("scVI training", LOG) as t:
            scvi_emb, scvi_log, scvi_model = run_scvi(
                adata,
                batch_key=args.batch_key,
                n_latent=args.n_latent,
                n_epochs=args.n_epochs,
                checkpoint_dir=ckpt,
            )
        adata.obsm["X_scVI"] = scvi_emb
        if ckpt:
            _save_latent(ckpt, "X_scVI", scvi_emb, fingerprint=ckpt_fingerprint)
        adata = compute_umap(adata, "X_scVI", "X_umap_scVI")
        n_ep = len(scvi_log) if scvi_log else "resumed"         # epochs trained in this run; a resumed model logs none
        embedding_summary.append({
            "method": "scVI",
            **_embedding_dim_summary(scvi_emb, "scVI"),
            "training_time_seconds": round(t.elapsed, 1),
            "n_epochs": n_ep,
        })

    # ------------------------------------------------------------------
    # scANVI
    # ------------------------------------------------------------------
    if "scANVI" in methods and scvi_model is not None:
        scanvi_cached = (
            _load_latent(ckpt, "X_scANVI", fingerprint=ckpt_fingerprint)
            if ckpt else None
        )
        with Timer("scANVI training", LOG) as t:
            if scanvi_cached is not None:
                LOG.info(f"  [resume] loaded X_scANVI from checkpoint {scanvi_cached.shape}; skipping training")
                scanvi_emb, scanvi_log = scanvi_cached, []
            else:
                scanvi_emb, scanvi_log = run_scanvi(adata, scvi_model, n_epochs=100)
                if ckpt:
                    _save_latent(ckpt, "X_scANVI", scanvi_emb,
                                 fingerprint=ckpt_fingerprint)
        adata.obsm["X_scANVI"] = scanvi_emb
        adata = compute_umap(adata, "X_scANVI", "X_umap_scANVI")
        n_ep = len(scanvi_log) if scanvi_log else "resumed"
        embedding_summary.append({
            "method": "scANVI",
            **_embedding_dim_summary(scanvi_emb, "scANVI"),
            "training_time_seconds": round(t.elapsed, 1),
            "n_epochs": n_ep,
        })
    elif "scANVI" in methods and scvi_model is None:
        LOG.warning("scANVI requires scVI to be run first; skipping")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    with Timer("Integration figures", LOG):
        fig_umap_grid(adata, methods, results_dir)
        fig_umap_by_batch(adata, methods, results_dir)
        fig_training_curves(scvi_log, scanvi_log, results_dir)
        fig_batch_mixing_density(adata, methods, results_dir)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    emb_df = pd.DataFrame(embedding_summary).set_index("method") if embedding_summary else pd.DataFrame()
    save_stats(emb_df, results_dir, "integration_embedding_summary")

    if scvi_log:
        save_stats(pd.DataFrame(scvi_log).set_index("epoch"), results_dir, "integration_scvi_training_log")
    if scanvi_log:
        save_stats(pd.DataFrame(scanvi_log).set_index("epoch"), results_dir, "integration_scanvi_training_log")

    # Per-method latent-health / actual-dimensionality provenance: report the
    # PRODUCED dimensionality and effective (non-collapsed) latent dims, keyed by
    # method, so a partially-collapsed latent is reconcilable from the metadata
    # alone (not just the requested n_latent arg).
    latent_health = {
        row["method"]: {
            "n_latent_dims": row["n_latent_dims"],
            "dim_type": row["dim_type"],
            "n_effective_latent_dims": row["n_effective_latent_dims"],
            "n_collapsed_latent_dims": row["n_collapsed_latent_dims"],
            "active_dim_fraction": row["active_dim_fraction"],
        }
        for row in embedding_summary
    }

    save_json({
        "methods_run": methods,
        "batch_key": args.batch_key,
        "n_latent": args.n_latent,
        "n_epochs_requested": args.n_epochs,
        "n_epochs_run": {row["method"]: row["n_epochs"] for row in embedding_summary},
        "random_seed": RANDOM_SEED,
        "embeddings_stored": [k for k in adata.obsm if k.startswith("X_")],
        "latent_health": latent_health,
        "software": get_software_versions(),
    }, results_dir, "integration_method_metadata")

    save_h5ad(adata, args.output, LOG)
    LOG.info("=== Step 05 complete ===")


if __name__ == "__main__":
    main()
