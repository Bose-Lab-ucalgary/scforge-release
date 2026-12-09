#!/usr/bin/env python
"""Empirical ceiling for iLISI: what would a PERFECTLY mixed atlas score?

iLISI normalises by (n_batches - 1), which assumes a neighbourhood could contain
all 12 studies in equal proportion. This cohort cannot: studies are very unequal
in size, and cells cluster by cell type first, so a cell can only neighbour the
studies that contributed its compartment.

Rather than argue that arithmetically, permute the labels and measure:

  observed            real study labels
  perfect-mix null    labels shuffled globally  -> ceiling if nothing but
                      sampling limited mixing
  within-compartment  labels shuffled inside each compartment -> ceiling that
                      also respects the cohort's composition, i.e. the most
                      mixing any integration could achieve on THIS data
"""
import sys
from pathlib import Path
import h5py, numpy as np
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S

A = S.atlas_path()
N, K = 60_000, 30
rng = np.random.default_rng(0)
with h5py.File(A) as f:
    n = f["obsm/X_scVI"].shape[0]
    sel = np.sort(rng.choice(n, N, replace=False))
    g = f["obs/geo_series"]
    cats = [c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]]
    study = g["codes"][:][sel].astype(int)
    gc = f["obs/consensus_coarse"]
    comp = gc["codes"][:][sel].astype(int)
    X = {k: f[f"obsm/{k}"][:][sel] for k in ("X_scVI", "X_harmony")}

nb = len(cats); ceil = np.log(nb)


def lisi_ent(idx, lab):
    nbl = lab[idx]
    inv = np.empty(len(lab)); ent = np.empty(len(lab))
    for i in range(len(lab)):
        _, c = np.unique(nbl[i], return_counts=True)
        p = c / c.sum()
        inv[i] = 1.0 / (p ** 2).sum()
        ent[i] = -(p * np.log(p)).sum() / ceil
    return float(np.median(inv)), float(np.mean(ent))


print(f"{N:,} cells, k={K}, {nb} studies\n")
for key in ("X_scVI", "X_harmony"):
    idx = NearestNeighbors(n_neighbors=K + 1, n_jobs=-1).fit(X[key]).kneighbors(
        X[key], return_distance=False)[:, 1:]
    r_l, r_e = lisi_ent(idx, study)
    p_l, p_e = lisi_ent(idx, rng.permutation(study))
    within = study.copy()
    for c in np.unique(comp):
        m = comp == c
        within[m] = rng.permutation(study[m])
    w_l, w_e = lisi_ent(idx, within)
    nz = lambda v: (v - 1) / (nb - 1)
    print(key)
    print(f"  observed           LISI {r_l:5.2f}  iLISI {nz(r_l):.3f}  entropy {r_e:.3f}")
    print(f"  perfect-mix null   LISI {p_l:5.2f}  iLISI {nz(p_l):.3f}  entropy {p_e:.3f}")
    print(f"  within-compartment LISI {w_l:5.2f}  iLISI {nz(w_l):.3f}  entropy {w_e:.3f}")
    print(f"  observed / achievable = {nz(r_l)/nz(w_l)*100:.0f}% of the "
          f"composition-respecting ceiling\n")
print("NULL DONE")
