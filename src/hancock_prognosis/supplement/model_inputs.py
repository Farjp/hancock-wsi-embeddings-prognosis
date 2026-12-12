"""Variables of the Clin+Path model (Table S3) and their encoded features.

Paper: Note S7 and Table S3 (25 variables, 8 clinical and 17 from the pathology
report, encoded as 101 features in seed 42).

Lists (a) the clinical and pathology-report variables that enter the Clin+Path
model, each tagged clinical or pathological with its data type, and (b) the
features they are encoded into (a numeric variable gives one feature; a
categorical variable gives one feature per category, including one for a
missing value). The categories are those of the training patients of seed 42.
Output: results/model_inputs/model_inputs.json
"""
from __future__ import annotations

import json
from pathlib import Path

from hancock_prognosis.data.splits import get_splits  # noqa: E402
from hancock_prognosis.data.preprocessing import (  # noqa: E402
    build_feature_store, load_clinical, load_pathological,
)
from hancock_prognosis.paths import REPO_ROOT, load_config, results_dir  # noqa: E402

OUT_DIR = results_dir("model_inputs")


def main():
    cfg = load_config("css")
    train_ids, _v, _te = get_splits(
        cfg.paths.split_file, val_fraction=cfg.model.val_fraction, val_seed=42)
    store = build_feature_store(
        cfg.paths, train_ids=list(train_ids), n_time_bins=cfg.model.n_time_bins,
        strict_baseline=True, use_tma_cell_density=False,
        competing_risk=cfg.model.competing_risk, target_kind=cfg.model.target_kind,
        use_wsi_lymphnode=False, use_wsi_primary_tumor=False,
        use_clinicopath=True, wsi_aggregation="mean", tma_only=False)

    enc = list(store.clinicopathological_features.columns)

    clin = load_clinical(Path(cfg.paths.clinical_json))
    path = load_pathological(Path(cfg.paths.pathological_json))
    clin_cols = {c.lower() for c in clin.columns}
    path_cols = {c.lower() for c in path.columns}

    # Map each encoded column back to its raw source field (longest raw-name prefix match).
    raw_fields = sorted({c.rsplit("_", 1)[0] if c.endswith("_nan") else c for c in enc})
    # Better: derive raw field per encoded col by matching known source columns.
    source_cols = sorted(set(clin.columns) | set(path.columns), key=len, reverse=True)

    def raw_of(col):
        for s in source_cols:
            if col == s or col.startswith(s + "_"):
                return s
        return col

    per_raw = {}
    for c in enc:
        r = raw_of(c)
        per_raw.setdefault(r, []).append(c)

    rows = []
    for r in sorted(per_raw):
        modality = ("clinical" if r.lower() in clin_cols
                    else "pathological" if r.lower() in path_cols else "derived")
        dtype = ("numeric" if len(per_raw[r]) == 1 and per_raw[r][0] == r
                 else "categorical (one-hot)")
        rows.append({"raw_field": r, "modality": modality, "dtype": dtype,
                     "n_encoded": len(per_raw[r]), "encoded_cols": sorted(per_raw[r])})

    out = {
        "n_raw_fields": len(per_raw),
        "n_encoded_cols": len(enc),
        "n_clinical_raw": sum(1 for x in rows if x["modality"] == "clinical"),
        "n_pathological_raw": sum(1 for x in rows if x["modality"] == "pathological"),
        "fields": rows,
        "all_encoded_cols": sorted(enc),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "model_inputs.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"raw fields = {len(per_raw)}  (clinical={out['n_clinical_raw']}, "
          f"pathological={out['n_pathological_raw']})")
    print(f"encoded cols = {len(enc)}")
    for x in rows:
        print(f"  [{x['modality'][:4]}] {x['raw_field']:<40} {x['dtype']:<22} x{x['n_encoded']}")
    print(f"\nWrote {(OUT_DIR / 'model_inputs.json').relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
