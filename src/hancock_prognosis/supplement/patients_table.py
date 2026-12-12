"""Patient characteristics by slide group (Table S8) and median follow-up.

Paper: Table S8 (all 763 patients, the 701 with a primary-tumor slide and the
369 with a lymph-node slide) and Note S15 (median follow-up).

Counts and percentages come from the structured data and the slide file
names; no model is fitted. Median follow-up (months) is the median of the
reverse Kaplan-Meier curve, that is, of the censoring times. "fu_css" and
"fu_rec" hold it for cancer-specific survival with the 9 deaths of unknown
cause counted as events (124 events) and for recurrence (175 events). "follow_up"
holds it for cancer-specific survival in all patients, the primary-tumor slide
group, the lymph-node slide group and patients with both slide types, with the
9 deaths of unknown cause censored (115 events; the medians of Table S8) and
counted as events (124 events).
Output: results/patients_table/patients_table.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

from hancock_prognosis.data import preprocessing as PP
from hancock_prognosis.paths import DATA_DIR, REPO_ROOT, results_dir

OUT_DIR = results_dir("patients_table")


def characteristics():
    cl = PP.load_clinical(DATA_DIR / "StructuredData" / "clinical_data.json")
    pa = PP.load_pathological(DATA_DIR / "StructuredData" / "pathological_data.json")
    cl = cl.reset_index() if "patient_id" not in cl.columns else cl
    pa = pa.reset_index() if "patient_id" not in pa.columns else pa
    df = cl.merge(pa, on="patient_id", validate="one_to_one").set_index("patient_id")
    assert len(df) == 763
    ln = PP.load_wsi_h5_paths(
        DATA_DIR / "WSI_UNI" / "WSI_UNI_encodings" / "WSI_LymphNode" / "h5_files")
    pt = PP.load_wsi_primary_tumor_paths(
        DATA_DIR / "WSI_UNI" / "WSI_UNI_encodings" / "WSI_PrimaryTumor")
    ln_ids, pt_ids = sorted(set(ln) & set(df.index)), sorted(set(pt) & set(df.index))
    assert len(ln_ids) == 369 and len(pt_ids) == 701, (len(ln_ids), len(pt_ids))
    split = json.load(open(DATA_DIR / "DataSplits_DataDictionaries" / "dataset_split_in.json"))
    print("split type", type(split), (list(split)[:3] if isinstance(split, dict) else split[:2]))
    if isinstance(split, dict):
        train = set(split.get("training") or split.get("train") or []); test = set(split.get("test") or [])
    else:
        train = {r["patient_id"] for r in split if r.get("dataset") == "training"}; test = {r["patient_id"] for r in split if r.get("dataset") == "test"}
    assert len(train) == 611 and len(test) == 152 and not (train & test), (len(train), len(test))

    raw = df.reset_index()
    csst, _ = PP.extract_survival_targets(raw.set_index("patient_id"), target_kind="os", competing_risk="censor")
    rect, _ = PP.extract_survival_targets(raw.set_index("patient_id"), target_kind="rfs_disease")
    assert int(csst.event.sum()) == 124 and len(csst) == 763
    assert int(rect.event.sum()) == 175 and len(rect) == 753

    def pct(n, d):
        v = 100.0 * n / d
        return "<1%" if 0 < v < 0.5 else f"{int(np.floor(v + 0.5))}%"
    def np_(n, d): return f"{n} ({pct(n, d)})"
    def rkm(t):
        """reverse Kaplan-Meier median: the censoring distribution's median"""
        k = KaplanMeierFitter().fit(t.duration.values, event_observed=1 - t.event.values)
        return float(k.median_survival_time_)
    POS = {"pN1", "pN1a", "pN2", "pN2a", "pN2b", "pN2c", "pN3", "pN3b"}
    def column(ids, name):
        d = df.loc[ids]; n = len(d); R = {}
        a = pd.to_numeric(d.age_at_initial_diagnosis)
        q1, med, q3 = np.percentile(a, 25), np.percentile(a, 50), np.percentile(a, 75)
        R["n"] = n; R["age"] = f"{med:.0f} ({q1:.0f} to {q3:.0f})"; R["age_raw"] = [float(med), float(q1), float(q3)]
        R["male"] = int((d.sex == "male").sum()); R["female"] = int((d.sex == "female").sum())
        site = d.primary_tumor_site
        for k, v in [("orophar", "Oropharynx"), ("larynx", "Larynx"), ("oral", "Oral_Cavity"), ("hypophar", "Hypopharynx"), ("cup", "CUP")]:
            R[k] = int((site == v).sum())
        T = d.pT_stage
        R["t12"] = int(T.isin(["pT1", "pT1a", "pT1b", "pT2"]).sum()); R["t34"] = int(T.isin(["pT3", "pT4a", "pT4b"]).sum())
        R["tx"] = int((T == "TX").sum()); R["tis"] = int((T == "pTis").sum())
        N = d.pN_stage
        R["n0"] = int((N == "pN0").sum()); R["npos"] = int(N.isin(POS).sum()); R["nx"] = int((N == "NX").sum())
        E = d.perinodal_invasion
        R["ene_yes"] = int((E == "yes").sum()); R["ene_no"] = int((E == "no").sum())
        R["ene_nv_n0nx"] = int((E.isna() & N.isin(["pN0", "NX"])).sum()); R["ene_nv_pos"] = int((E.isna() & N.isin(POS)).sum())
        R["ene_yes_pos"] = int(((E == "yes") & N.isin(POS)).sum()); R["ene_no_pos"] = int(((E == "no") & N.isin(POS)).sum())
        R["lvi"] = int((d.lymphovascular_invasion_L == "yes").sum()); R["pni"] = int((d.perineural_invasion_Pn == "yes").sum())
        S_ = d.resection_status
        R["r0"] = int((S_ == "R0").sum()); R["r12"] = int(S_.isin(["R1", "R2"]).sum()); R["rx"] = int((S_ == "RX").sum())
        G_ = d.grading
        R["g12"] = int(G_.isin(["G1", "G2"]).sum()); R["g3"] = int((G_ == "G3").sum()); R["gp16"] = int((G_ == "hpv_association_p16").sum())
        H = d.hpv_association_p16
        R["p16pos"] = int((H == "positive").sum()); R["p16neg"] = int((H == "negative").sum()); R["p16nt"] = int((H == "not_tested").sum())
        R["gp16_all_p16pos"] = bool(((G_ == "hpv_association_p16") == (H == "positive")).all())
        rt = d.adjuvant_radiotherapy == "yes"; crt = d.adjuvant_radiochemotherapy == "yes"; sy = d.adjuvant_systemic_therapy == "yes"
        R["surg"] = int((~rt & ~crt & ~sy & d.adjuvant_systemic_therapy.notna()).sum())
        R["rt"] = int((rt & ~crt & ~sy).sum()); R["crt"] = int(crt.sum())
        R["tx_other"] = n - R["surg"] - R["rt"] - R["crt"]
        c_ = csst.loc[ids]; r_ = rect.loc[rect.index.intersection(ids)]
        R["css_events"] = int(c_.event.sum()); R["css_unknown"] = int((d.survival_status_with_cause == "deceased").sum())
        R["rec_events"] = int(r_.event.sum()); R["rec_n"] = int(len(r_))
        R["fu_css"] = rkm(c_); R["fu_rec"] = rkm(r_)
        R["train"] = len(set(ids) & train); R["test"] = len(set(ids) & test)
        assert R["male"] + R["female"] == n
        assert R["orophar"] + R["larynx"] + R["oral"] + R["hypophar"] + R["cup"] == n
        assert R["t12"] + R["t34"] + R["tx"] + R["tis"] == n
        assert R["n0"] + R["npos"] + R["nx"] == n
        assert R["ene_yes"] + R["ene_no"] + R["ene_nv_n0nx"] + R["ene_nv_pos"] == n
        assert R["r0"] + R["r12"] + R["rx"] == n
        assert R["g12"] + R["g3"] + R["gp16"] == n
        assert R["p16pos"] + R["p16neg"] + R["p16nt"] == n
        assert R["train"] + R["test"] == n
        return R
    res = {"all": column(sorted(df.index), "all"), "pt": column(pt_ids, "pt"), "ln": column(ln_ids, "ln")}
    res["both"] = {"ln_pt": len(set(ln_ids) & set(pt_ids))}
    # rows the treatment row leaves out
    d_ = df.copy()
    o = d_[~(((d_.adjuvant_radiotherapy != "yes") & (d_.adjuvant_radiochemotherapy != "yes") & (d_.adjuvant_systemic_therapy == "no")) | ((d_.adjuvant_radiotherapy == "yes") & (d_.adjuvant_radiochemotherapy != "yes") & (d_.adjuvant_systemic_therapy != "yes")) | (d_.adjuvant_radiochemotherapy == "yes"))]
    print("treatment other:\n", o[["adjuvant_radiotherapy", "adjuvant_systemic_therapy", "adjuvant_radiochemotherapy", "adjuvant_treatment_intent"]])
    for k in ("all", "pt", "ln"):
        print(k, json.dumps(res[k]))
    print("n both", res["both"])
    return res


def follow_up():
    cl=PP.load_clinical(DATA_DIR / "StructuredData" / "clinical_data.json")
    cl=cl.reset_index() if "patient_id" not in cl.columns else cl
    cl=cl.set_index("patient_id")
    ln=set(PP.load_wsi_h5_paths(
        DATA_DIR / "WSI_UNI" / "WSI_UNI_encodings" / "WSI_LymphNode" / "h5_files"))&set(cl.index)
    pt=set(PP.load_wsi_primary_tumor_paths(
        DATA_DIR / "WSI_UNI" / "WSI_UNI_encodings" / "WSI_PrimaryTumor"))&set(cl.index)
    def rkm(ids,ev):
        d=cl.loc[sorted(ids)]
        t=pd.to_numeric(d.days_to_last_information)/30.4375
        e=(d.survival_status_with_cause.isin(ev)).astype(int).values
        k=KaplanMeierFitter().fit(t.values,event_observed=1-e)
        return float(k.median_survival_time_)
    out = {}
    for name,ids in [("all",set(cl.index)),("pt",pt),("ln",ln),("both",ln&pt)]:
        out[name] = {"n": len(ids), "tumor_specific_only": rkm(ids,["deceased tumor specific"]),
                     "with_unknown_cause": rkm(ids,["deceased tumor specific","deceased"])}
        print(name,len(ids),"tumor specific only: %.2f"%out[name]["tumor_specific_only"],"; with unknown cause: %.2f"%out[name]["with_unknown_cause"])
    return out


def main():
    res = characteristics()
    res["follow_up"] = follow_up()
    out = OUT_DIR / "patients_table.json"
    json.dump(res, open(out, "w"), indent=1)
    print(f"Wrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
