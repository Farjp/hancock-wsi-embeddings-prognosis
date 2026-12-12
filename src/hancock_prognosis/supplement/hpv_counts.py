"""Tumor site and HPV/p16 status of the patients, and the events among them.

Paper: Note S11 (HPV/p16 tested in 330 of the 331 oropharyngeal patients, in the
2 with unknown primary and in none of the 430 others; of the 74 oropharyngeal
test patients, 30 HPV/p16-positive and 44 negative, with 2 and 7 of the 9
events).

No model is fitted and no result of the paper is recomputed. The module counts
patients and events by tumor site and HPV/p16 status
  (a) in HANCOCK's 763 patients (the pathology-report file), and
  (b) in the training-plus-validation patients and the test patients of the
      two endpoints, cancer-specific survival and recurrence (split of seed 42;
      the test patients are the same in every seed).
Output: results/hpv_counts/hpv_counts.txt (the printed counts)
"""
from __future__ import annotations

import contextlib
import io
import json
import warnings
from collections import Counter

from hancock_prognosis.data.preprocessing import build_feature_store  # noqa: E402
from hancock_prognosis.data.splits import get_splits  # noqa: E402
from hancock_prognosis.paths import DATA_DIR, load_config, results_dir  # noqa: E402

warnings.filterwarnings("ignore")
OUT_DIR = results_dir("hpv_counts")


def counts():
    path = json.load(open(DATA_DIR / "StructuredData" / "pathological_data.json"))
    site = {str(r["patient_id"]): str(r["primary_tumor_site"]) for r in path}
    p16 = {str(r["patient_id"]): str(r["hpv_association_p16"]) for r in path}
    assert len(site) == 763

    def group(pid):
        if site[pid] == "Oropharynx":
            return "oropharynx, p16 " + p16[pid]
        return "other site (" + ("p16 " + p16[pid] if p16[pid] != "not_tested" else "p16 not tested") + ")"

    print("(a) HANCOCK's 763 patients: tumor site by HPV/p16 status")
    x = Counter((site[p], p16[p]) for p in site)
    for k in sorted(x):
        print(f"    {k[0]:12s} {k[1]:11s} {x[k]:4d}")
    print("    tested:", sum(v for k, v in x.items() if k[1] != "not_tested"), "of 763;",
          "tested and oropharynx:", sum(v for k, v in x.items() if k[1] != "not_tested" and k[0] == "Oropharynx"),
          "of", sum(v for k, v in x.items() if k[0] == "Oropharynx"), "oropharyngeal patients")

    def table(title, ids, events):
        print(title)
        n, e = Counter(), Counter()
        for p, ev in zip(ids, events):
            n[group(p)] += 1
            e[group(p)] += int(ev)
        for g in sorted(n):
            print(f"    {g:34s} patients {n[g]:4d}   events {e[g]:3d}")
        oro = [g for g in n if g.startswith("oropharynx")]
        print(f"    {'oropharynx, all':34s} patients {sum(n[g] for g in oro):4d}   events {sum(e[g] for g in oro):3d}")
        print(f"    {'all':34s} patients {sum(n.values()):4d}   events {sum(e.values()):3d}")

    print()
    print("(b) the two endpoints: all patients with the endpoint, training+validation and test (split of seed 42; the test "
          "patients are the same in every seed)")
    for kind, name in (("os", "cancer-specific survival"), ("rfs_disease", "recurrence")):
        cfg = load_config("recurrence")
        cfg.model.target_kind = kind
        tr, va, te = get_splits(cfg.paths.split_file, val_fraction=cfg.model.val_fraction, val_seed=42)
        store = build_feature_store(
            cfg.paths, train_ids=list(tr), n_time_bins=cfg.model.n_time_bins, strict_baseline=True,
            use_tma_cell_density=False, competing_risk=cfg.model.competing_risk, target_kind=kind,
            use_wsi_lymphnode=False, use_wsi_primary_tumor=False, use_clinicopath=True, wsi_aggregation="mean",
            tma_only=False)
        t = store.targets
        if kind == "os":
            print("    target columns:", list(t.columns))
        ecol = [c for c in t.columns if "event" in c.lower()]
        assert len(ecol) == 1, ecol
        for label, ids in (("training and validation", list(tr) + list(va)), ("test", list(te))):
            k = [p for p in ids if p in t.index]
            table(f"  {name}, {label} patients ({len(k)} with the endpoint of {len(ids)})", k, t.loc[k, ecol[0]].tolist())


def main():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        counts()
    text = buf.getvalue()
    print(text, end="")
    (OUT_DIR / "hpv_counts.txt").write_text(text)


if __name__ == "__main__":
    main()
