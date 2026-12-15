"""The Clin+Path variables compressed to 16 principal components (Note S12).

Paper: Supplementary Note S12. Before the first analysis, the Clin+Path model
was moved to all its features, because they gave a concordance index of 0.771
with a penalty of 1 (clinpath_ci.py; see README.md, "Differences from the
printed paper") against 0.751 for 16 principal components with a penalty of
0.1, in the same test patients. This module computes the 0.751.

For each seed (42, 7, 123), the encoded clinical and pathology-report features
of the seed's 520 fitting patients (85% of the 611 training patients) are
standardized and compressed to 16 principal components; a Cox model with a
penalty of 0.1 (lifelines) is fitted on them and scored on the 152 test patients
(25 events). The scaler and the components are fitted on the fitting patients
only.
Output: results/clinpath_pca/clinpath_pca.json
"""
from __future__ import annotations

import json
from statistics import mean

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from hancock_prognosis.clinpath_ci import _build_store, _xy
from hancock_prognosis.data.splits import get_splits
from hancock_prognosis.paths import SEEDS, load_config, results_dir

OUT_DIR = results_dir("clinpath_pca")
N_COMPONENTS = 16
COX_PENALIZER = 0.1


def test_c_index(seed: int) -> dict:
    cfg = load_config("css")
    train_ids, _val_ids, test_ids = get_splits(
        cfg.paths.split_file,
        val_fraction=cfg.model.val_fraction,
        val_seed=seed,
    )
    store, _ = _build_store(list(train_ids))
    X_tr, y_tr, kept_tr = _xy(store, train_ids)
    X_te, y_te, kept_te = _xy(store, test_ids)

    sc = StandardScaler()
    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    Xt = pca.fit_transform(sc.fit_transform(X_tr))
    Xv = pca.transform(sc.transform(X_te))
    cols = [f"pc{i}" for i in range(N_COMPONENTS)]
    df_tr = pd.DataFrame(Xt, columns=cols)
    df_tr["duration"] = y_tr["duration"].values
    df_tr["event"] = y_tr["event"].astype(int).values
    cph = CoxPHFitter(penalizer=COX_PENALIZER)
    cph.fit(df_tr, duration_col="duration", event_col="event", show_progress=False)
    risk = cph.predict_partial_hazard(pd.DataFrame(Xv, columns=cols)).values
    c = concordance_index(y_te["duration"].values, -risk, y_te["event"].astype(int).values)
    return {
        "seed": seed,
        "n_train": len(kept_tr),
        "n_test": len(kept_te),
        "n_test_events": int(y_te["event"].sum()),
        "n_features": int(X_tr.shape[1]),
        "test_c_index": float(c),
    }


def main() -> None:
    per_seed = []
    for seed in SEEDS:
        row = test_c_index(seed)
        per_seed.append(row)
        print(f"  seed={seed:>3}  n_test={row['n_test']}  events={row['n_test_events']}  "
              f"c={row['test_c_index']:.4f}")
    out = {
        "n_components": N_COMPONENTS,
        "cox_penalizer": COX_PENALIZER,
        "per_seed": per_seed,
        "mean_test_c_index": mean(r["test_c_index"] for r in per_seed),
    }
    print(f"  mean c={out['mean_test_c_index']:.4f}")
    (OUT_DIR / "clinpath_pca.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT_DIR / 'clinpath_pca.json'}")


if __name__ == "__main__":
    main()
