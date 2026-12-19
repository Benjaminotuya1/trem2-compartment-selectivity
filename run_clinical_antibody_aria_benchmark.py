"""
OPTION 1 CLINICAL BENCHMARK (Local, ~2 seconds):
Maps the exact published epitopes of 7 Phase 3 clinical anti-Abeta monoclonal antibodies
onto our force-field-free 9-fibril multi-probe (5.0 A VHH and 8.0 A IgG Fab) SASA atlas
and tests quantitative correlation with published Phase 3 clinical ARIA-E incidence rates!
Also places the proposed C-terminal V40-I41-A42 plaque gate on the same clinical Pareto map.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

OUT = Path(__file__).resolve().parent
RES = OUT / "results_local"

df_per = pd.read_csv(RES / "nine_fibril_multiprobe_full_per_residue.csv")

# Published Phase 3 clinical anti-Abeta antibodies:
# Exact epitope ranges & pivotal Phase 3 ARIA-E rates (%) from primary NEJM/JAMA/JAMA Neurol trials:
#   Aducanumab   (EMERGE/ENGAGE high-dose 10 mg/kg; Budd Haeberlein 2022 JPAD): E3-D7, ARIA-E = 35.2%
#   Gantenerumab (GRADUATE I/II; Bateman 2023 NEJM): E3-S8 + H13-F20 (conformational), ARIA-E = 24.9%
#   Donanemab    (TRAILBLAZER-ALZ 2; Sims 2023 JAMA): pE3-F4 (N3pG, residues 3-7), ARIA-E = 24.0%
#   Bapineuzumab (Studies 301/302 carriers; Salloway 2014 NEJM): D1-R5, ARIA-E = 15.3% (15.3% APOE4+ / ~17% overall)
#   Lecanemab    (Clarity AD; van Dyck 2023 NEJM): D1-G9 (protofibril-preferring), ARIA-E = 12.6%
#   Solanezumab  (EXPEDITION3; Honig 2018 NEJM): K16-A21 (monomer/mid-region), ARIA-E = 0.9%
#   Crenezumab   (CREAD/CREAD2; Ostrowitzki 2022 JAMA Neurol): H13-V24 (IgG4 low-effector), ARIA-E = 0.3%
ANTIBODIES = [
    ("Aducanumab",   "EMERGE/ENGAGE",      "IgG1", [3, 4, 5, 6, 7],                  35.2, "E3-D7 (N-term)"),
    ("Gantenerumab", "GRADUATE I/II",      "IgG1", [3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18, 19, 20], 24.9, "E3-S8 + H13-F20"),
    ("Donanemab",    "TRAILBLAZER-ALZ 2",  "IgG1", [3, 4, 5, 6, 7],                  24.0, "pE3-D7 (N3pG)"),
    ("Bapineuzumab", "Studies 301/302",    "IgG1", [1, 2, 3, 4, 5],                  15.3, "D1-R5 (N-term)"),
    ("Lecanemab",    "Clarity AD",         "IgG1", [1, 2, 3, 4, 5, 6, 7, 8, 9],      12.6, "D1-G9 (Protofibril)"),
    ("Solanezumab",  "EXPEDITION3",        "IgG1", [16, 17, 18, 19, 20, 21],          0.9, "K16-A21 (Mid-region)"),
    ("Crenezumab",   "CREAD/CREAD2",       "IgG4", [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24], 0.3, "H13-V24 (Mid-region)"),
    ("V40-I41-A42 Gate (Proposed)", "In Silico Design", "VHH-TREM2", [40, 41, 42],    np.nan, "V40-I41-A42 (C-term)"),
]

rows = []
for name, trial, isotype, res_ids, aria_e, ep_lbl in ANTIBODIES:
    sub = df_per[df_per["ResID"].isin(res_ids)]
    # Sum epitope SASA per fibril, then average across plaque (n=4) and CAA (n=5)
    by_fib = sub.groupby(["PDB", "Compartment"])[["SASA_1.4A", "SASA_5.0A", "SASA_8.0A"]].sum().reset_index()
    p_sub = by_fib[by_fib["Compartment"] == "Plaque_Abeta42"]
    v_sub = by_fib[by_fib["Compartment"] == "Vessel_CAA_Abeta40"]

    # Normalize by epitope length (mean SASA per epitope residue at 8.0 A IgG Fab scale and 5.0 A VHH scale)
    L = len(res_ids)
    p_8_tot = float(p_sub["SASA_8.0A"].mean())
    v_8_tot = float(v_sub["SASA_8.0A"].mean())
    p_8_per = p_8_tot / L
    v_8_per = v_8_tot / L
    p_5_per = float(p_sub["SASA_5.0A"].mean()) / L
    v_5_per = float(v_sub["SASA_5.0A"].mean()) / L

    # Plaque coverage count (how many of 4 plaque fibrils expose >15 A^2 total at 8.0 A)
    p_cov_8 = int((p_sub["SASA_8.0A"] > 15.0).sum())
    v_hit_8 = int((v_sub["SASA_8.0A"] > 15.0).sum())

    rows.append({
        "Antibody": name, "Trial": trial, "Isotype": isotype, "Epitope": ep_lbl,
        "Phase3_ARIA_E_pct": aria_e,
        "Plaque_8A_Total": round(p_8_tot, 1), "CAA_8A_Total": round(v_8_tot, 1),
        "Plaque_8A_PerRes": round(p_8_per, 1), "CAA_8A_PerRes": round(v_8_per, 1),
        "Plaque_5A_PerRes": round(p_5_per, 1), "CAA_5A_PerRes": round(v_5_per, 1),
        "Plaque_Folds_Hit_n4": p_cov_8, "CAA_Folds_Hit_n5": v_hit_8,
        "Selectivity_Index_P_minus_V_8A": round(p_8_per - v_8_per, 1),
    })

df_ab = pd.DataFrame(rows)
df_ab.to_csv(RES / "clinical_antibody_aria_benchmark.csv", index=False)

clin = df_ab.dropna(subset=["Phase3_ARIA_E_pct"])
rho_per, p_rho_per = spearmanr(clin["CAA_8A_PerRes"], clin["Phase3_ARIA_E_pct"])
r_per, p_r_per = pearsonr(clin["CAA_8A_PerRes"], clin["Phase3_ARIA_E_pct"])
rho_tot, p_rho_tot = spearmanr(clin["CAA_8A_Total"], clin["Phase3_ARIA_E_pct"])

print("=== 7-ANTIBODY PHASE 3 CLINICAL ARIA-E BENCHMARK VS. 9-FIBRIL CRYO-EM 8.0 A SASA ===")
print(df_ab[["Antibody","Isotype","Epitope","Phase3_ARIA_E_pct","Plaque_8A_PerRes","CAA_8A_PerRes","Plaque_Folds_Hit_n4","CAA_Folds_Hit_n5","Selectivity_Index_P_minus_V_8A"]].to_string(index=False))
print(f"\nCorrelation (CAA 8.0 A SASA per epitope residue vs. Phase 3 ARIA-E %, n=7 clinical mAbs):")
print(f"  Spearman rho = {rho_per:.3f} (p = {p_rho_per:.4f})")
print(f"  Pearson  r   = {r_per:.3f} (p = {p_r_per:.4f})")
print(f"Correlation (CAA 8.0 A Total SASA vs. Phase 3 ARIA-E %, n=7 clinical mAbs):")
print(f"  Spearman rho = {rho_tot:.3f} (p = {p_rho_tot:.4f})")
