"""Recompute clinical_antibody_quadrant_multilayer_960pt.csv with 1.4 A SASA/res as primary metric + 5.0 A reach check (zero f>0.01 contradiction)."""
from pathlib import Path
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent / "results_local"
df_per = pd.read_csv(RES / "nine_fibril_960pt_per_residue.csv")
df_ml = df_per[df_per["Multi_Layer"]].copy()

ANTIBODIES = [
    ("Aducanumab",   "EMERGE/ENGAGE",      "IgG1", [3, 4, 5, 6, 7],                  35.2, "E3-D7 (N-term)"),
    ("Gantenerumab", "GRADUATE I/II",      "IgG1", [3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18, 19, 20], 24.9, "E3-S8 + H13-F20"),
    ("Donanemab",    "TRAILBLAZER-ALZ 2",  "IgG1", [3, 4, 5, 6, 7],                  24.0, "pE3-D7 (N3pG)"),
    ("Bapineuzumab", "Studies 301/302",    "IgG1", [1, 2, 3, 4, 5],                  15.3, "D1-R5 (N-term)"),
    ("Lecanemab",    "Clarity AD",         "IgG1", [1, 2, 3, 4, 5, 6, 7, 8, 9],      12.6, "D1-G9 (Protofibril)"),
    ("Solanezumab",  "EXPEDITION3",        "IgG1", [16, 17, 18, 19, 20, 21],          0.9, "K16-A21 (Mid-region)"),
    ("Crenezumab",   "CREAD/CREAD2",       "IgG4", [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24], 0.3, "H13-V24 (Mid-region)"),
    ("V40-I41-A42 Region", "C-term ref.",  "VHH-TREM2", [40, 41, 42],                 np.nan, "V40-I41-A42 (C-term)"),
]

rows = []
for name, trial, isotype, res_ids, aria_e, ep_lbl in ANTIBODIES:
    sub = df_ml[df_ml["ResID"].isin(res_ids)]
    p14, v14, p5, v5, pf14, vf14 = [], [], [], [], [], []
    p_res, v_res, p_nz5, v_nz5 = 0, 0, 0, 0
    for (pid, comp), grp in sub.groupby(["PDB", "Compartment"]):
        rg = grp[grp["Resolved"]]
        if rg.empty: continue
        m14 = float(rg["SASA_1.4A"].mean()); m5 = float(rg["SASA_5.0A"].mean())
        mf14 = float(rg["Frac_1.4A"].mean())
        if comp == "Plaque_Abeta42":
            p_res += 1; p14.append(m14); p5.append(m5); pf14.append(mf14)
            if m5 > 0.0: p_nz5 += 1
        else:
            v_res += 1; v14.append(m14); v5.append(m5); vf14.append(mf14)
            if m5 > 0.0: v_nz5 += 1
    rows.append({
        "Antibody": name, "Trial": trial, "Isotype": isotype, "Epitope": ep_lbl,
        "Phase3_ARIA_E_pct": aria_e,
        "Plaque_Resolved_n4": p_res, "CAA_MultiLayer_Resolved_n4": v_res,
        "Plaque_1.4A_PerRes": round(float(np.mean(p14)), 1) if p14 else np.nan,
        "CAA_1.4A_PerRes": round(float(np.mean(v14)), 1) if v14 else np.nan,
        "Plaque_Frac_1.4A": round(float(np.mean(pf14)), 4) if pf14 else np.nan,
        "CAA_Frac_1.4A": round(float(np.mean(vf14)), 4) if vf14 else np.nan,
        "Plaque_5A_PerRes": round(float(np.mean(p5)), 1) if p5 else np.nan,
        "CAA_5A_PerRes": round(float(np.mean(v5)), 1) if v5 else np.nan,
        "Plaque_NonZero_5A_n4": p_nz5, "CAA_NonZero_5A_n4": v_nz5,
    })

df_out = pd.DataFrame(rows)
df_out.to_csv(RES / "clinical_antibody_quadrant_multilayer_960pt.csv", index=False)
print(df_out[["Antibody","Epitope","Phase3_ARIA_E_pct","Plaque_1.4A_PerRes","CAA_1.4A_PerRes","Plaque_Frac_1.4A","CAA_Frac_1.4A","Plaque_NonZero_5A_n4","CAA_NonZero_5A_n4"]].to_string(index=False))
