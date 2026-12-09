"""Tests for biology-aware Leiden resolution selection (step 07).

The selection logic must be a PURE function over per-resolution metrics so it
can be exercised without running Leiden. Metrics are keyed by resolution and
each value carries: silhouette (mean), n_clusters, min_cluster_fraction.

Rationale: selecting argmax(mean silhouette) tends to under-cluster a
tumor-microenvironment atlas because silhouette rewards few, well-separated
clusters and merges related subtypes (CD4/CD8/Treg, myeloid subsets). The
rule does not collapse to a coarse resolution when finer resolutions are still
valid (all clusters above a min-size fraction, silhouette above a floor).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bin"))

from importlib import import_module

mod = import_module("07_cluster")
select_resolution_from_metrics = mod.select_resolution_from_metrics


def _m(silhouette, n_clusters, min_cluster_fraction):
    return {
        "silhouette": silhouette,
        "n_clusters": n_clusters,
        "min_cluster_fraction": min_cluster_fraction,
    }


def test_finer_resolution_wins_over_coarse_silhouette_max():
    """Finest passing resolution.

    Silhouette is maximized at the coarsest resolution (0.3), but finer
    resolutions all keep clusters above the min fraction and silhouette above
    the floor. The chosen resolution is the FINEST passing one, not 0.3.
    The silhouette falls monotonically with resolution.
    """
    metrics = {
        0.3: _m(silhouette=0.220, n_clusters=11, min_cluster_fraction=0.0019),
        0.5: _m(silhouette=0.191, n_clusters=15, min_cluster_fraction=0.0048),
        0.8: _m(silhouette=0.110, n_clusters=19, min_cluster_fraction=0.0018),
        1.0: _m(silhouette=0.097, n_clusters=23, min_cluster_fraction=0.0018),
        1.5: _m(silhouette=0.103, n_clusters=26, min_cluster_fraction=0.0019),
        2.0: _m(silhouette=0.099, n_clusters=32, min_cluster_fraction=0.0018),
    }
    chosen = select_resolution_from_metrics(
        metrics, min_cluster_fraction=0.001, silhouette_floor=0.05, default_resolution=1.0
    )
    assert chosen == 2.0


def test_degenerate_tiny_cluster_resolution_rejected():
    """A finer resolution that spawns a tiny degenerate cluster (below the min
    fraction) must be rejected; the finest *passing* resolution is chosen."""
    metrics = {
        0.5: _m(silhouette=0.20, n_clusters=10, min_cluster_fraction=0.05),
        1.0: _m(silhouette=0.15, n_clusters=18, min_cluster_fraction=0.02),
        2.0: _m(silhouette=0.14, n_clusters=30, min_cluster_fraction=0.0001),  # degenerate
    }
    chosen = select_resolution_from_metrics(
        metrics, min_cluster_fraction=0.01, silhouette_floor=0.05, default_resolution=1.0
    )
    assert chosen == 1.0


def test_fallback_when_all_below_silhouette_floor():
    """When no resolution clears the silhouette floor, fall back to the
    default resolution if it satisfies the min-size guard."""
    metrics = {
        0.3: _m(silhouette=0.02, n_clusters=8, min_cluster_fraction=0.05),
        1.0: _m(silhouette=0.01, n_clusters=20, min_cluster_fraction=0.02),
        2.0: _m(silhouette=0.005, n_clusters=30, min_cluster_fraction=0.02),
    }
    chosen = select_resolution_from_metrics(
        metrics, min_cluster_fraction=0.01, silhouette_floor=0.05, default_resolution=1.0
    )
    assert chosen == 1.0


def test_fallback_default_not_size_valid_uses_best_size_valid_silhouette():
    """If the default resolution itself fails the min-size guard and nothing
    clears the floor, fall back to the silhouette-max among size-valid
    resolutions (never an invalid one)."""
    metrics = {
        0.3: _m(silhouette=0.03, n_clusters=8, min_cluster_fraction=0.05),
        0.8: _m(silhouette=0.04, n_clusters=12, min_cluster_fraction=0.03),
        1.0: _m(silhouette=0.02, n_clusters=20, min_cluster_fraction=0.0001),  # default invalid
    }
    chosen = select_resolution_from_metrics(
        metrics, min_cluster_fraction=0.01, silhouette_floor=0.5, default_resolution=1.0
    )
    assert chosen == 0.8


def test_empty_metrics_returns_default():
    chosen = select_resolution_from_metrics(
        {}, min_cluster_fraction=0.01, silhouette_floor=0.05, default_resolution=1.0
    )
    assert chosen == 1.0


def test_all_size_invalid_returns_global_silhouette_max():
    """Pathological: every resolution has a degenerate tiny cluster. Fall back
    to the global silhouette-max so the function always returns a tested res."""
    metrics = {
        0.5: _m(silhouette=0.08, n_clusters=10, min_cluster_fraction=0.0001),
        1.0: _m(silhouette=0.12, n_clusters=18, min_cluster_fraction=0.0001),
        2.0: _m(silhouette=0.04, n_clusters=30, min_cluster_fraction=0.0001),
    }
    chosen = select_resolution_from_metrics(
        metrics, min_cluster_fraction=0.01, silhouette_floor=0.05, default_resolution=0.8
    )
    assert chosen == 1.0
