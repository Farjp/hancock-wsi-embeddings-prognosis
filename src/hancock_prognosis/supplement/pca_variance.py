"""Share of variance kept by the 16 principal components of the WSI embeddings
(Note S15).

For each of the four WSI comparisons (primary-tumor and lymph-node WSI,
cancer-specific survival and recurrence) and each seed (42, 7, 123), this
module takes the embeddings of the training patients who have the slide,
applies the processing that complementarity.test_c_marginal applies to the
modality (drop columns with variance <= 1e-8, standardize, both fitted on the
training patients), fits PCA with 16 components, and records the sum of the 16
explained-variance ratios.

No survival model is fitted and no outcome is used. The patients are those of
wsi_comparisons.designs_getter. Two further records per fit: whether those
patients equal the training patients of wsi_comparisons.standalone_getter (the
modality-alone model); and the share of the modality-alone model's own PCA,
which is fitted on the embeddings exactly as test_b_modality_standalone does
(no variance filter, no further standardization). store_scaler_n counts the
training patients with the slide on whom build_feature_store fits its
StandardScaler.

Output: results/pca_variance/pca_variance.json
"""
from __future__ import annotations

import json
import platform
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np                              # noqa: E402
import pandas as pd                             # noqa: E402
import sklearn                                  # noqa: E402

from hancock_prognosis import wsi_comparisons as NS  # noqa: E402
from hancock_prognosis.data import preprocessing as PP  # noqa: E402
from hancock_prognosis.paths import results_dir  # noqa: E402

SI = NS.SI
CELLS = NS.CELLS
OUT = results_dir("pca_variance")


# ------------------------------------------------------------- h5 load cache
# build_feature_store re-reads every h5 file on each call (about 10 GB over
# both modalities). This wrapper memoizes the per-directory result and returns
# a copy; the values are the same as without it.
_orig_load_wsi_h5_dir = PP.load_wsi_h5_dir
_H5_CACHE: dict = {}


def _cached_load_wsi_h5_dir(h5_dir):
    key = str(h5_dir)
    if key not in _H5_CACHE:
        _H5_CACHE[key] = _orig_load_wsi_h5_dir(h5_dir)
    df = _H5_CACHE[key]
    return None if df is None else df.copy()


PP.load_wsi_h5_dir = _cached_load_wsi_h5_dir


# ------------------------------------------------------------------ the PCA

def fit_pca(modality: str, target_kind: str, seed: int) -> dict:
    """Fit the paper's PCA for one comparison and seed; return the fit and its sizes."""
    d = NS.designs_getter(modality, target_kind)(seed)
    mod_tr, mod_te = d["modality_X_tr"], d["modality_X_te"]
    m_cols, m_sc = SI._filter_train_only(mod_tr)
    Xm_tr_std = m_sc.transform(mod_tr[m_cols].values)
    Xm_te_std = m_sc.transform(mod_te[m_cols].values)
    _, _, pca = SI._pca_pair(Xm_tr_std, Xm_te_std, k=SI.PCA_K)
    return {"pca": pca, "n_train": int(mod_tr.shape[0]),
            "n_features_raw": int(mod_tr.shape[1]), "n_features_kept": int(len(m_cols)),
            "train_ids": [str(p) for p in mod_tr.index]}


def fit_standalone_pca(modality: str, target_kind: str, seed: int) -> dict:
    """The modality-alone model's PCA: raw embeddings, as complementarity.test_b_modality_standalone,
    no filter, no re-standardization."""
    X_tr, X_te, _y_tr, _y_te = NS.standalone_getter(modality, target_kind)(seed)
    _, _, pca = SI._pca_pair(X_tr.values, X_te.values, k=SI.PCA_K)
    return {"pca": pca, "n_train": int(X_tr.shape[0]),
            "train_ids": [str(p) for p in X_tr.index]}


def store_scaler_n(modality: str, target_kind: str, seed: int) -> int:
    """Training patients with the slide: the rows on which build_feature_store fits
    its StandardScaler (data/preprocessing.py, train_mask = df.index.isin(train_ids))."""
    cfg = NS._config(target_kind)
    tr, _v, _te = NS.get_splits(cfg.paths.split_file,
                                val_fraction=cfg.model.val_fraction, val_seed=seed)
    store = NS._wsi_store(cfg, tr, modality)
    wdf = store.wsi_lymphnode if modality == "lymphnode" else store.wsi_primary_tumor
    return int(wdf.index.isin(tr).sum())


def share_of(pca) -> float:
    return float(pca.explained_variance_ratio_.sum())


def pca_share(modality: str, target_kind: str, seed: int) -> float:
    """Share of the training patients' standardized embedding variance kept by 16 components."""
    return share_of(fit_pca(modality, target_kind, seed)["pca"])


# --------------------------------------------------------------------- main

def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cells = []
    for key, modality, target_kind in CELLS:
        per_seed = []
        for seed in SI.SEEDS:
            r = fit_pca(modality, target_kind, seed)
            ratios = [float(x) for x in r["pca"].explained_variance_ratio_]
            # Same patients as the modality-alone model?
            X_tr, _X_te, _y_tr, _y_te = NS.standalone_getter(modality, target_kind)(seed)
            same = sorted(str(p) for p in X_tr.index) == sorted(r["train_ids"])
            sa = fit_standalone_pca(modality, target_kind, seed)
            n_scaler = store_scaler_n(modality, target_kind, seed)
            per_seed.append({
                "seed": seed, "n_train": r["n_train"],
                "n_features_raw": r["n_features_raw"],
                "n_features_kept": r["n_features_kept"],
                "n_components": int(r["pca"].n_components_),
                "share": share_of(r["pca"]),
                "ratios": ratios,
                "standalone_train_ids_identical": bool(same),
                "standalone_n_train": int(X_tr.shape[0]),
                "standalone_share": share_of(sa["pca"]),
                "standalone_n_components": int(sa["pca"].n_components_),
                "store_scaler_n": n_scaler,
            })
            print(f"{key} seed {seed}: n_train {r['n_train']}, kept {r['n_features_kept']}, "
                  f"share {share_of(r['pca']):.10f}, standalone share {share_of(sa['pca']):.10f}, "
                  f"store_scaler_n {n_scaler}, standalone ids identical: {same}",
                  flush=True)
        cells.append({"cell": key, "modality": modality, "target_kind": target_kind,
                      "per_seed": per_seed})

    flat = [(c["cell"], s["seed"], s["share"]) for c in cells for s in c["per_seed"]]
    lo = min(flat, key=lambda t: t[2])
    hi = max(flat, key=lambda t: t[2])
    sflat = [(c["cell"], s["seed"], s["standalone_share"]) for c in cells for s in c["per_seed"]]
    slo = min(sflat, key=lambda t: t[2])
    shi = max(sflat, key=lambda t: t[2])
    max_diff = max(abs(s["standalone_share"] - s["share"]) for c in cells for s in c["per_seed"])
    result = {
        "pca_k": SI.PCA_K,
        "seeds": list(SI.SEEDS),
        "n_fits": len(flat),
        "min_share": {"cell": lo[0], "seed": lo[1], "share": lo[2]},
        "max_share": {"cell": hi[0], "seed": hi[1], "share": hi[2]},
        "min_standalone_share": {"cell": slo[0], "seed": slo[1], "share": slo[2]},
        "max_standalone_share": {"cell": shi[0], "seed": shi[1], "share": shi[2]},
        "max_abs_diff_standalone_vs_share": max_diff,
        "all_standalone_train_ids_identical": all(
            s["standalone_train_ids_identical"] for c in cells for s in c["per_seed"]),
        "cells": cells,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "processing": ("Training patients with the slide; columns with variance <= 1e-8 "
                       "dropped and the rest standardized, both on the training patients "
                       "(SI._filter_train_only); PCA(16, random_state=0) as SI._pca_pair; "
                       "share = sum of explained_variance_ratio_."),
    }
    (OUT / "pca_variance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"min {lo}\nmax {hi}\nstandalone min {slo}\nstandalone max {shi}\n"
          f"max abs diff {max_diff:.3e}\nwall time {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
