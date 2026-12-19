"""
COMPREHENSIVE LOCAL STRUCTURAL & BIOINFORMATICS AUDIT FOR ACS CHEMICAL NEUROSCIENCE
Zero GPU required — 100% deterministic, force-field-free structural analyses + honest
re-analysis of the existing 80 exploratory OBC2 MD/MM-GBSA trajectories:
  1. Full per-residue multi-probe SASA (1.4, 3.0, 5.0, 8.0 A) across all 9 patient cryo-EM fibrils
  2. Quantitative mapping of Kober et al. (2016, eLife) experimental TREM2 alanine-scan/AD-variant
     mutagenesis panel onto PDB:5UD7 SASA + exploratory fibril contact occupancies
  3. Steric ApoE/phospholipid corona occlusion analysis (replacing Debye-Huckel)
  4. Non-parametric & pose-cluster re-analysis of existing 64 + 16 exploratory MD trajectories
     (medians, IQRs, min-max ranges, bimodal pose stratification, outlier sensitivity; zero p-values
     on n=8 seeded placements, zero unphysical enthalpy-ratio "affinity" claims)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from Bio.PDB import MMCIFParser

OUT = Path(__file__).resolve().parent
CUR = OUT.parent / "002_structure_curation"
STRUCT = OUT / "structures"
RES = OUT / "results_local"
RES.mkdir(exist_ok=True)

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
STD_AA = {
    "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
    "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"
}

COHORT = [
    ("7Q4B", "Plaque_Abeta42", "Type I (Sporadic AD)"),
    ("7Q4M", "Plaque_Abeta42", "Type II (FAD/AD)"),
    ("8EZD", "Plaque_Abeta42", "Parenchymal Abeta42"),
    ("8EZE", "Plaque_Abeta42", "Parenchymal Abeta42"),
    ("8QN6", "Vessel_CAA_Abeta40", "CAA Type 2"),
    ("8QN7", "Vessel_CAA_Abeta40", "CAA Type 3"),
    ("8FF2", "Vessel_CAA_Abeta40", "Meningocortical CAA"),
    ("8FF3", "Vessel_CAA_Abeta40", "Meningocortical CAA"),
    ("8BG0", "Vessel_CAA_Abeta40", "Vascular Abeta40"),
]

PROBES = (1.4, 3.0, 5.0, 8.0)


def fib_sphere(n=96):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi)*np.cos(theta), np.sin(phi)*np.sin(theta), np.cos(phi)], axis=1)


def find_cif(pid):
    for p in CUR.rglob(f"{pid}_asm1.cif"):
        return p
    for p in CUR.rglob(f"{pid}.cif"):
        return p
    return None


def compute_multiprobe_sasa_fibril(pid, comp, desc):
    cif = find_cif(pid)
    if cif is None:
        raise FileNotFoundError(f"Could not locate CIF for {pid}")
    parser = MMCIFParser(QUIET=True)
    model = next(parser.get_structure(pid, str(cif)).get_models())

    kept, coms = [], []
    for ch in model.get_chains():
        res_list = [r for r in ch.get_residues() if r.get_resname().strip() in STD_AA]
        if len(res_list) < 20:
            continue
        pts_c = np.array([a.get_coord() for r in res_list for a in r.get_atoms() if a.element != "H"])
        if len(pts_c) == 0:
            continue
        c = pts_c.mean(axis=0)
        if any(np.linalg.norm(c - kc) < 2.5 for kc in coms):
            continue
        kept.append((ch.id, res_list))
        coms.append(c)

    coms_arr = np.array(coms)
    axis = int(np.argmax(coms_arr.var(axis=0)))
    order = np.argsort(coms_arr[:, axis])
    ordered = [kept[i] for i in order]
    n_ch = len(ordered)
    int_idx = set(range(max(0, n_ch // 2 - 1), min(n_ch, n_ch // 2 + 1))) if n_ch >= 4 else set(range(n_ch))

    xyz, rad, is_int, rids, rnames, ch_ids = [], [], [], [], [], []
    all_rids = {}
    for ci, (cid, rlist) in enumerate(ordered):
        for r in rlist:
            rid = int(r.get_id()[1])
            rn = r.get_resname().strip()
            all_rids[rid] = rn
            for a in r.get_atoms():
                if a.element == "H":
                    continue
                el = a.element.strip().upper()
                xyz.append(a.get_coord())
                rad.append(VDW.get(el, 1.70))
                is_int.append(ci in int_idx)
                rids.append(rid)
                rnames.append(rn)
                ch_ids.append(ci)

    xyz = np.array(xyz); rad = np.array(rad); is_int = np.array(is_int)
    rids = np.array(rids); ch_ids = np.array(ch_ids)

    pts = fib_sphere(96)
    res_sasa = {}
    for probe in PROBES:
        radii = rad + probe
        tree = cKDTree(xyz)
        max_r = float(radii.max())
        int_indices = np.where(is_int)[0]
        s_map = {}
        for i in int_indices:
            c = xyz[i]; r = radii[i]
            nbrs = [j for j in tree.query_ball_point(c, r + max_r) if j != i]
            tp = c + r * pts
            if not nbrs:
                area = 4.0 * np.pi * r * r
            else:
                nc = xyz[nbrs]; nr2 = radii[nbrs] ** 2
                d2 = ((tp[:, None, :] - nc[None, :, :]) ** 2).sum(axis=2)
                area = 4.0 * np.pi * r * r * ((~np.any(d2 < nr2[None, :], axis=1)).sum() / 96.0)
            key = (int(ch_ids[i]), int(rids[i]))
            s_map[key] = s_map.get(key, 0.0) + area
        df_tmp = pd.DataFrame([{"ch": k[0], "rid": k[1], "sasa": v} for k, v in s_map.items()])
        res_sasa[probe] = df_tmp.groupby("rid")["sasa"].mean().to_dict() if not df_tmp.empty else {}

    per_res_rows = []
    for rid in range(1, 43):
        per_res_rows.append({
            "PDB": pid, "Compartment": comp, "Polymorph": desc,
            "ResID": rid, "ResName": all_rids.get(rid, "ABSENT"),
            "Resolved": rid in all_rids,
            "SASA_1.4A": round(res_sasa[1.4].get(rid, 0.0), 2),
            "SASA_3.0A": round(res_sasa[3.0].get(rid, 0.0), 2),
            "SASA_5.0A": round(res_sasa[5.0].get(rid, 0.0), 2),
            "SASA_8.0A": round(res_sasa[8.0].get(rid, 0.0), 2),
        })

    def reg_sum(p, res_tuple):
        return round(sum(res_sasa[p].get(r, 0.0) for r in res_tuple), 1)

    summary_row = {
        "PDB": pid, "Compartment": comp, "Polymorph": desc,
        "Chains_Total": n_ch, "Interior_Chains": len(int_idx),
        "Resolved_Core": f"{min(all_rids)}-{max(all_rids)}",
        "Has_ALA42": 42 in all_rids,
        "ALA42_1.4A": reg_sum(1.4, (42,)),
        "ALA42_3.0A": reg_sum(3.0, (42,)),
        "ALA42_5.0A": reg_sum(5.0, (42,)),
        "ALA42_8.0A": reg_sum(8.0, (42,)),
        "I41_A42_1.4A": reg_sum(1.4, (41, 42)),
        "I41_A42_5.0A": reg_sum(5.0, (41, 42)),
        "I41_A42_8.0A": reg_sum(8.0, (41, 42)),
        "E3_D7_1.4A": reg_sum(1.4, (3, 4, 5, 6, 7)),
        "E3_D7_3.0A": reg_sum(3.0, (3, 4, 5, 6, 7)),
        "E3_D7_5.0A": reg_sum(5.0, (3, 4, 5, 6, 7)),
        "E3_D7_8.0A": reg_sum(8.0, (3, 4, 5, 6, 7)),
        "H13_K16_5.0A": reg_sum(5.0, (13, 14, 15, 16)),
        "E22_D23_5.0A": reg_sum(5.0, (22, 23)),
        "N27_K28_5.0A": reg_sum(5.0, (27, 28)),
    }
    return summary_row, per_res_rows


def run_kober2016_mapping():
    """
    Maps published Kober et al. (2016, eLife 5:e20391) experimental mutagenesis & AD-variant
    data directly onto PDB:5UD7 multi-probe SASA (1.4 A, 5.0 A) and our exploratory MD contact maps.
    """
    cif = STRUCT / "5UD7.cif"
    parser = MMCIFParser(QUIET=True)
    model = next(parser.get_structure("5UD7", str(cif)).get_models())
    chA = list(model.get_chains())[0]
    res_list = [r for r in chA.get_residues() if r.get_resname().strip() in STD_AA]

    xyz, rad, rids, rnames = [], [], [], []
    for r in res_list:
        rid = int(r.get_id()[1])
        rn = r.get_resname().strip()
        for a in r.get_atoms():
            if a.element == "H":
                continue
            xyz.append(a.get_coord())
            rad.append(VDW.get(a.element.strip().upper(), 1.70))
            rids.append(rid)
            rnames.append(rn)
    xyz = np.array(xyz); rad = np.array(rad); rids = np.array(rids)
    pts = fib_sphere(96)

    sasa_5ud7 = {}
    for probe in (1.4, 5.0):
        radii = rad + probe
        tree = cKDTree(xyz)
        max_r = float(radii.max())
        s_map = {}
        for i in range(len(xyz)):
            c = xyz[i]; r = radii[i]
            nbrs = [j for j in tree.query_ball_point(c, r + max_r) if j != i]
            tp = c + r * pts
            if not nbrs:
                area = 4.0 * np.pi * r * r
            else:
                nc = xyz[nbrs]; nr2 = radii[nbrs] ** 2
                d2 = ((tp[:, None, :] - nc[None, :, :]) ** 2).sum(axis=2)
                area = 4.0 * np.pi * r * r * ((~np.any(d2 < nr2[None, :], axis=1)).sum() / 96.0)
            s_map[int(rids[i])] = s_map.get(int(rids[i]), 0.0) + area
        sasa_5ud7[probe] = s_map

    # Load exploratory MD contact occupancies for TREM2_WT on 7Q4B, 8QN6, 7Q4M, 8FF2
    df_c64 = pd.read_csv(OUT / "trem2_seated_results" / "trem2_seated_contacts_64rep.csv")
    df_crep = pd.read_csv(OUT / "trem2_rep_results" / "trem2_replication_contacts.csv")

    def get_t2_occ(df, var, fib):
        sub = df[(df["Variant"] == var) & (df["Fibril"] == fib)] if "Variant" in df.columns else df[df["Fibril"] == fib]
        out = {}
        if sub.empty:
            return out
        s = str(sub.iloc[0]["Top_TREM2_Contacts"])
        for tok in s.split(","):
            tok = tok.strip()
            if ":" not in tok:
                continue
            rstr, pstr = tok.split(":")
            num = int("".join(ch for ch in rstr if ch.isdigit()))
            out[num] = round(float(pstr.replace("%", "").strip()), 1)
        return out

    occ_7q4b = get_t2_occ(df_c64, "TREM2_WT", "7Q4B")
    occ_8qn6 = get_t2_occ(df_c64, "TREM2_WT", "8QN6")
    occ_7q4m = get_t2_occ(df_crep, "TREM2_WT", "7Q4M")
    occ_8ff2 = get_t2_occ(df_crep, "TREM2_WT", "8FF2")

    # Kober et al. (2016, eLife 5:e20391) experimentally characterized TREM2 ectodomain residues
    kober_panel = [
        (38, "TYR", "Y38C", "NHD / Core", "Buried core; causes severe misfolding & ER retention (NHD)"),
        (66, "THR", "T66M", "NHD / Core", "Buried core; causes severe misfolding & ER retention (NHD)"),
        (46, "ARG", "R46A", "Basic Patch", "Surface basic patch; reduces anionic/GAG cell-surface binding"),
        (47, "ARG", "R47H", "Basic Patch (AD)", "AD risk variant; preserves fold, impairs anionic/GAG & cell-surface binding"),
        (48, "LYS", "K48A", "Basic Patch", "Surface basic patch; impairs anionic/GAG cell-surface binding"),
        (62, "ARG", "R62H", "Basic Patch (AD)", "AD risk variant; preserves fold, reduces anionic/cell-surface binding"),
        (76, "ARG", "R76A", "Basic Patch", "Surface basic patch; major determinant of anionic/GAG binding"),
        (77, "ARG", "R77A", "Basic Patch", "Surface basic patch; major determinant of anionic/GAG binding"),
        (87, "ASP", "D87N", "AD Surface", "AD risk variant; surface-exposed, modest stability/binding effect"),
        (41, "MET", "M41",  "Hydrophobic Apex", "CDR1 hydrophobic rim; contributes to phospholipid/ApoE interface"),
        (44, "TRP", "W44",  "Hydrophobic Apex", "CDR1 hydrophobic apex; lipid/liposome recognition hotspot"),
        (69, "LEU", "L69",  "Hydrophobic Apex", "CDR2 hydrophobic apex; lipid/liposome recognition hotspot"),
        (71, "LEU", "L71",  "Hydrophobic Apex", "CDR2 hydrophobic apex; lipid/liposome recognition hotspot"),
        (74, "PHE", "F74",  "Hydrophobic Apex", "CDR2 hydrophobic apex; adjacent to basic patch"),
        (75, "LEU", "L75",  "CDR2 Rim", "CDR2 hydrophobic/basic transition rim"),
        (78, "TRP", "W78",  "Basic/Rim", "Adjacent to R76/R77; pi-cation / hydrophobic rim"),
    ]

    rows = []
    for rid, rname, mut, region, pheno in kober_panel:
        rows.append({
            "ResID": rid, "WT_Res": rname, "Kober2016_Mutant": mut,
            "Structural_Region": region,
            "SASA_5UD7_1.4A": round(sasa_5ud7[1.4].get(rid, 0.0), 1),
            "SASA_5UD7_5.0A": round(sasa_5ud7[5.0].get(rid, 0.0), 1),
            "Occ_7Q4B_Plaque_pct": occ_7q4b.get(rid, 0.0),
            "Occ_7Q4M_Plaque_pct": occ_7q4m.get(rid, 0.0),
            "Occ_8QN6_CAA_pct": occ_8qn6.get(rid, 0.0),
            "Occ_8FF2_CAA_pct": occ_8ff2.get(rid, 0.0),
            "Kober2016_Experimental_Phenotype": pheno,
        })
    df_k = pd.DataFrame(rows)
    df_k.to_csv(RES / "kober2016_trem2_epitope_mapping.csv", index=False)
    return df_k


def run_steric_corona_analysis():
    """
    Physically grounded steric occlusion model (replacing Debye-Huckel):
    Compares fibril-epitope radial accessibility against an ApoE/phospholipid corona shell
    (thickness t_c = 0 to 35 A) for three engagement modalities:
      - Direct microglial TREM2 Ig-like ectodomain (31.4 x 36.6 x 39.3 A; CDR protrusion ~8 A)
      - Compact nanobody / VHH domain (~25 x 40 A; CDR3 protrusion ~14-18 A)
      - Full IgG Fab arm (~40 x 50 x 70 A; paratope reach ~10 A, severe lateral crowding)
    """
    rows = []
    for tc in [0, 5, 10, 15, 20, 25, 30, 35]:
        # Effective steric clearance: positive means paratope/binding patch can reach naked fibril
        # surface; negative means blocked unless corona has gaps/fenestrations.
        trem2_clear = 8.0 - tc
        vhh_clear = 16.0 - tc
        fab_clear = 10.0 - tc
        # Minimum lateral fenestration diameter needed for unobstructed access (footprint + 2*hydration)
        rows.append({
            "Corona_Thickness_A": tc,
            "TREM2_Direct_Clearance_A": trem2_clear,
            "TREM2_Accessible_Continuous_Coat": trem2_clear >= 0,
            "VHH_CDR3_Clearance_A": vhh_clear,
            "VHH_Accessible_Continuous_Coat": vhh_clear >= 0,
            "IgG_Fab_Clearance_A": fab_clear,
            "IgG_Accessible_Continuous_Coat": fab_clear >= 0,
            "Min_Gap_Diameter_TREM2_A": 36.6,
            "Min_Gap_Diameter_VHH_A": 25.0,
            "Min_Gap_Diameter_IgG_Fab_A": 50.0,
        })
    df_sc = pd.DataFrame(rows)
    df_sc.to_csv(RES / "steric_corona_occlusion_analysis.csv", index=False)
    return df_sc


def run_honest_exploratory_md_reanalysis():
    """
    Non-parametric + pose-cluster re-analysis of existing 64 + 16 exploratory OBC2 trajectories.
    No p-values on n=8 seeded placements, no enthalpy-ratio "affinity" claims.
    Explicitly reports medians, IQRs, min-max ranges, and multimodal pose clusters.
    """
    df64 = pd.read_csv(OUT / "trem2_seated_results" / "trem2_seated_raw_64rep.csv")
    dfrep = pd.read_csv(OUT / "trem2_rep_results" / "trem2_replication_7q4m_8ff2_raw.csv")

    rows = []
    for (var, fib), grp in df64.groupby(["Variant", "Fibril"], sort=False):
        vals = grp["dG_kcal_mol"].values
        bf = grp["Bound_Pct"].values / 100.0
        # Pose-cluster classification for transparency (Deep <= -70, Intermediate -70..-55, Peripheral > -55)
        n_deep = int((vals <= -70.0).sum())
        n_mid = int(((vals > -70.0) & (vals <= -55.0)).sum())
        n_periph = int((vals > -55.0).sum())
        rows.append({
            "Campaign": "Primary_64rep",
            "Variant": var,
            "Fibril": fib,
            "N_Replicates": len(vals),
            "Median_dH_OBC2": round(float(np.median(vals)), 2),
            "IQR_dH_OBC2": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 2),
            "Min_dH_OBC2": round(float(np.min(vals)), 2),
            "Max_dH_OBC2": round(float(np.max(vals)), 2),
            "Mean_dH_OBC2": round(float(np.mean(vals)), 2),
            "SD_dH_OBC2": round(float(np.std(vals, ddof=1)), 2),
            "All_Bound_100pct_Count": int((bf >= 0.999).sum()),
            "Min_Bound_Frac": round(float(np.min(bf)), 2),
            "Pose_Deep_le_m70": n_deep,
            "Pose_Mid_m70_m55": n_mid,
            "Pose_Periph_gt_m55": n_periph,
        })

    for fib, grp in dfrep.groupby("Fibril", sort=False):
        vals = grp["dG_total"].values
        vdw = grp["dG_vdW"].values
        egb = grp["dG_elec_GB"].values
        bf = grp["Bound_Pct"].values / 100.0
        rows.append({
            "Campaign": "Polymorph_Replication_16rep",
            "Variant": "TREM2_WT",
            "Fibril": fib,
            "N_Replicates": len(vals),
            "Median_dH_OBC2": round(float(np.median(vals)), 2),
            "IQR_dH_OBC2": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 2),
            "Min_dH_OBC2": round(float(np.min(vals)), 2),
            "Max_dH_OBC2": round(float(np.max(vals)), 2),
            "Mean_dH_OBC2": round(float(np.mean(vals)), 2),
            "SD_dH_OBC2": round(float(np.std(vals, ddof=1)), 2),
            "All_Bound_100pct_Count": int((bf >= 0.999).sum()),
            "Min_Bound_Frac": round(float(np.min(bf)), 2),
            "Pose_Deep_le_m70": int((vals <= -70.0).sum()),
            "Pose_Mid_m70_m55": int(((vals > -70.0) & (vals <= -55.0)).sum()),
            "Pose_Periph_gt_m55": int((vals > -55.0).sum()),
            "Median_vdW": round(float(np.median(vdw)), 2),
            "Median_Elec_GB": round(float(np.median(egb)), 2),
        })

    df_md = pd.DataFrame(rows)
    df_md.to_csv(RES / "exploratory_md_pose_clusters_summary.csv", index=False)

    # Outlier check on WT 8QN6 (the single 80%-bound replicate at -1.0 kcal/mol)
    wt_8qn6 = df64[(df64["Variant"] == "TREM2_WT") & (df64["Fibril"] == "8QN6")]
    wt_8qn6_no_out = wt_8qn6[wt_8qn6["Bound_Pct"] >= 99.9]
    outlier_check = {
        "WT_8QN6_all8_median": round(float(wt_8qn6["dG_kcal_mol"].median()), 2),
        "WT_8QN6_all8_mean": round(float(wt_8qn6["dG_kcal_mol"].mean()), 2),
        "WT_8QN6_7bound_median": round(float(wt_8qn6_no_out["dG_kcal_mol"].median()), 2),
        "WT_8QN6_7bound_mean": round(float(wt_8qn6_no_out["dG_kcal_mol"].mean()), 2),
        "WT_8QN6_outlier_val": round(float(wt_8qn6[wt_8qn6["Bound_Pct"] < 99.9]["dG_kcal_mol"].iloc[0]), 2),
    }
    return df_md, outlier_check


def main():
    summary_rows, all_per_res = [], []
    for pid, comp, desc in COHORT:
        srow, pr_rows = compute_multiprobe_sasa_fibril(pid, comp, desc)
        summary_rows.append(srow)
        all_per_res.extend(pr_rows)

    df_sum = pd.DataFrame(summary_rows)
    df_per = pd.DataFrame(all_per_res)
    df_sum.to_csv(RES / "nine_fibril_multiprobe_summary.csv", index=False)
    df_per.to_csv(RES / "nine_fibril_multiprobe_full_per_residue.csv", index=False)

    # Identify plaque-selective residues across all 9 fibrils at 5.0 A (VHH) and 8.0 A (IgG)
    plaque_sel = []
    for rid in range(1, 43):
        sub_p = df_per[(df_per["ResID"] == rid) & (df_per["Compartment"] == "Plaque_Abeta42")]
        sub_v = df_per[(df_per["ResID"] == rid) & (df_per["Compartment"] == "Vessel_CAA_Abeta40")]
        p_5 = sub_p["SASA_5.0A"].values; v_5 = sub_v["SASA_5.0A"].values
        p_8 = sub_p["SASA_8.0A"].values; v_8 = sub_v["SASA_8.0A"].values
        plaque_sel.append({
            "ResID": rid,
            "ResName": sub_p[sub_p["Resolved"]]["ResName"].iloc[0] if sub_p["Resolved"].any() else "N/A",
            "Plaque_Resolved_n4": int(sub_p["Resolved"].sum()),
            "CAA_Resolved_n5": int(sub_v["Resolved"].sum()),
            "Plaque_Exposed_5A_n4": int((p_5 > 10.0).sum()),
            "CAA_Exposed_5A_n5": int((v_5 > 10.0).sum()),
            "Plaque_Mean_5A": round(float(p_5.mean()), 1),
            "CAA_Mean_5A": round(float(v_5.mean()), 1),
            "Plaque_Exposed_8A_n4": int((p_8 > 10.0).sum()),
            "CAA_Exposed_8A_n5": int((v_8 > 10.0).sum()),
            "Plaque_Mean_8A": round(float(p_8.mean()), 1),
            "CAA_Mean_8A": round(float(v_8.mean()), 1),
        })
    df_psel = pd.DataFrame(plaque_sel)
    df_psel.to_csv(RES / "nine_fibril_plaque_vs_caa_residue_selectivity.csv", index=False)

    df_kober = run_kober2016_mapping()
    df_sc = run_steric_corona_analysis()
    df_md, outlier_check = run_honest_exploratory_md_reanalysis()

    master = {
        "n_fibrils": len(df_sum),
        "plaque_ALA42_exposed_5A_count": int((df_sum[df_sum["Compartment"]=="Plaque_Abeta42"]["ALA42_5.0A"] > 10.0).sum()),
        "plaque_ALA42_exposed_8A_count": int((df_sum[df_sum["Compartment"]=="Plaque_Abeta42"]["ALA42_8.0A"] > 10.0).sum()),
        "caa_ALA42_exposed_any_count": int((df_sum[df_sum["Compartment"]=="Vessel_CAA_Abeta40"]["ALA42_1.4A"] > 0.0).sum()),
        "plaque_E3_D7_exposed_1.4A_count": int((df_sum[df_sum["Compartment"]=="Plaque_Abeta42"]["E3_D7_1.4A"] > 10.0).sum()),
        "caa_E3_D7_exposed_1.4A_count": int((df_sum[df_sum["Compartment"]=="Vessel_CAA_Abeta40"]["E3_D7_1.4A"] > 10.0).sum()),
        "wt_8qn6_outlier_sensitivity": outlier_check,
    }
    with open(RES / "acscn_master_summary.json", "w") as f:
        json.dump(master, f, indent=2)

    print("=== 1. 9-FIBRIL MULTI-PROBE SUMMARY (1.4, 3.0, 5.0, 8.0 A) ===")
    print(df_sum[["PDB","Compartment","Resolved_Core","ALA42_1.4A","ALA42_3.0A","ALA42_5.0A","ALA42_8.0A","E3_D7_1.4A","E3_D7_5.0A","E3_D7_8.0A"]].to_string(index=False))
    print("\n=== 2. PLAQUE-RESTRICTED RESIDUES (Exposed >=3/4 Plaque, 0/5 CAA at 5.0 A) ===")
    print(df_psel[(df_psel["Plaque_Exposed_5A_n4"] >= 3) & (df_psel["CAA_Exposed_5A_n5"] == 0)].to_string(index=False))
    print("\n=== 3. KOBER 2016 MUTAGENESIS MAPPING ON 5UD7 ===")
    print(df_kober[["ResID","Kober2016_Mutant","Structural_Region","SASA_5UD7_1.4A","SASA_5UD7_5.0A","Occ_7Q4B_Plaque_pct","Occ_7Q4M_Plaque_pct","Occ_8QN6_CAA_pct","Occ_8FF2_CAA_pct"]].to_string(index=False))
    print("\n=== 4. HONEST EXPLORATORY MD POSE-CLUSTER SUMMARY ===")
    print(df_md[["Campaign","Variant","Fibril","Median_dH_OBC2","IQR_dH_OBC2","Min_dH_OBC2","Max_dH_OBC2","Pose_Deep_le_m70","Pose_Mid_m70_m55","Pose_Periph_gt_m55"]].to_string(index=False))
    print("\n=== 5. WT 8QN6 OUTLIER CHECK ===")
    print(json.dumps(outlier_check, indent=2))


if __name__ == "__main__":
    main()
