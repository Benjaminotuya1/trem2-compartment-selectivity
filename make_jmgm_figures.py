"""
Generate 5 sequential, print-legible (>=10.5 pt base font) 300-DPI figures + Graphical Abstract
for Journal of Molecular Graphics and Modelling (JMGM, Elsevier).
Strictly distinguishes RESOLVED vs. UNRESOLVED (gray) vs. SEQ_ABSENT (hatched) at 960-pt quadrature,
excludes single-chain 8QN7 from multi-layer averages, drops confounded ARIA r-values, and integrates
Perera et al. (2026) XL-MS ApoE-apex vs. basic-belt architecture.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT = Path(__file__).resolve().parent
RES = OUT / "results_local"
FIG = OUT / "figures_jmgm"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

C_PLAQUE = "#1D4E89"
C_TYPE2  = "#5B8FB9"
C_CAA    = "#C0392B"
C_MUT    = "#D97706"
C_VHH    = "#0F766E"
C_GRAY   = "#64748B"


def make_fig1():
    df_per = pd.read_csv(RES / "nine_fibril_960pt_per_residue.csv")
    df_sum = pd.read_csv(RES / "nine_fibril_960pt_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.55, 1.0]})

    order = ["7Q4B", "8EZD", "8EZE", "7Q4M", "8QN6", "8FF2", "8FF3", "8BG0", "8QN7"]
    ch_map = df_sum.set_index("PDB")["Chains_Total"].to_dict()
    lbl_map = {
        "7Q4B": f"7Q4B Plaque I ({ch_map['7Q4B']} ch)",
        "8EZD": f"8EZD Plaque ({ch_map['8EZD']} ch)",
        "8EZE": f"8EZE Plaque ({ch_map['8EZE']} ch)",
        "7Q4M": f"7Q4M Plaque II ({ch_map['7Q4M']} ch)",
        "8QN6": f"8QN6 CAA 2 ({ch_map['8QN6']} ch)",
        "8FF2": f"8FF2 CAA MC ({ch_map['8FF2']} ch)",
        "8FF3": f"8FF3 CAA MC ({ch_map['8FF3']} ch)",
        "8BG0": f"8BG0 CAA ({ch_map['8BG0']} ch)",
        "8QN7": f"8QN7 CAA 3 ({ch_map['8QN7']} ch*)",
    }

    mat = np.full((len(order), 42), np.nan)
    seq_abs = np.zeros((len(order), 42), dtype=bool)
    for i, pid in enumerate(order):
        sub = df_per[df_per["PDB"] == pid].set_index("ResID")
        for r in range(1, 43):
            if sub.loc[r, "Status"] == "RESOLVED":
                mat[i, r - 1] = sub.loc[r, "Frac_5.0A"]
            elif sub.loc[r, "Status"] == "SEQ_ABSENT":
                seq_abs[i, r - 1] = True

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#E2E8F0")  # Light gray strictly for UNRESOLVED / SEQ_ABSENT
    im = ax1.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=0.055)

    # Mark SEQ_ABSENT (I41-A42 in Abeta40) with diagonal hatching
    for i in range(len(order)):
        for j in range(42):
            if seq_abs[i, j]:
                ax1.add_patch(mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#CBD5E1", ec="#64748B", lw=0.4, hatch="///"))

    ax1.axhline(3.5, color=C_CAA, lw=2.0, ls="--")
    ax1.axhline(7.5, color="#475569", lw=1.2, ls=":")
    ax1.add_patch(mpatches.Rectangle((38.5, -0.48), 3.0, 8.96, fill=False, ec=C_MUT, lw=2.2))

    ax1.set_yticks(range(len(order)))
    ax1.set_yticklabels([lbl_map[p] for p in order], fontsize=9.0)
    ax1.set_xticks([0, 4, 9, 14, 19, 24, 29, 34, 39, 41])
    ax1.set_xticklabels(["1", "5", "10", "15", "20", "25", "30", "35", "40", "42"])
    ax1.set_xlabel("Aβ Residue Number (Gray = Unresolved; Hatched = Sequence-Absent)")
    ax1.set_title("A. 960-Pt Scale-Free Accessible Fraction f (5.0 Å Probe)", pad=22)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.032, pad=0.02)
    cbar.set_label("Accessible Fraction f (0–1, 5.0 Å)", fontsize=9.5)
    ax1.text(40.0, -0.62, "V40–A42\n(Plaque Gate)", color="#B45309", fontsize=8.8, fontweight="bold", ha="center", va="bottom")

    # Panel B: 960-point multi-probe SASA of ALA42 vs VAL40 in 4 plaque folds
    probes = [1.4, 3.0, 5.0, 8.0]
    styles = {
        "7Q4B": (C_PLAQUE, "-", "o", "7Q4B (Type I) — ALA42"),
        "8EZD": (C_VHH, "-", "s", "8EZD (Plaque) — ALA42"),
        "8EZE": ("#2563EB", "--", "^", "8EZE (Plaque) — ALA42"),
        "7Q4M": (C_MUT, "-", "D", "7Q4M (Type II) — ALA42"),
    }
    for pid, (col, ls, mk, lab) in styles.items():
        sub = df_per[(df_per["PDB"] == pid) & (df_per["ResID"] == 42)].iloc[0]
        ax2.plot(probes, [sub[f"SASA_{p}A"] for p in probes], color=col, ls=ls, marker=mk, lw=2.2, ms=6.5, label=lab)
    sub40 = df_per[(df_per["PDB"] == "7Q4M") & (df_per["ResID"] == 40)].iloc[0]
    ax2.plot(probes, [sub40[f"SASA_{p}A"] for p in probes], color=C_MUT, ls=":", marker="*", lw=2.4, ms=9.5, label="7Q4M (Type II) — VAL40")
    ax2.set_xticks(probes)
    ax2.set_xticklabels(["1.4 Å\n(Water)", "3.0 Å\n(Peptide)", "5.0 Å\n(VHH)", "8.0 Å\n(IgG Fab)"])
    ax2.set_ylabel("Interior-Chain SASA (Å², 960-pt)")
    ax2.set_ylim(-12, 410)
    ax2.set_title("B. ALA42 Burial in 7Q4M vs. VAL40 Rescue (4/4)")
    ax2.legend(frameon=True, fontsize=8.6, loc="upper left")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_1_NineFibril_960pt_Landscape.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    """Figure 2: Clean Multi-Layer Clinical Phase 3 Antibody 2D Quadrant Map (NO r-value, 8QN7 excluded)."""
    df = pd.read_csv(RES / "clinical_antibody_quadrant_multilayer_960pt.csv")
    clin = df.dropna(subset=["Phase3_ARIA_E_pct"]).copy()
    prop = df[df["Phase3_ARIA_E_pct"].isna()].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: 2D Quadrant Map (CAA Multi-Layer 8.0 A SASA vs Plaque 8.0 A SASA)
    ax1.axvspan(-8, 22, ymin=0.35, ymax=1.0, color="#F0FDFA", alpha=0.9, zorder=0)
    ax1.axvspan(38, 134, ymin=0.0, ymax=1.0, color="#FEF2F2", alpha=0.55, zorder=0)
    ax1.text(13, 226, "Unoccupied Low-CAA\nPlaque-Gate Quadrant", color=C_VHH, fontsize=9.0, fontweight="bold", ha="center", va="top")
    ax1.text(86, 226, "All 7 Clinical Phase 3 mAbs\n(46–121 Å²/res on Multi-Layer CAA)", color="#991B1B", fontsize=9.0, fontweight="bold", ha="center", va="top")

    sc = ax1.scatter(
        clin["CAA_8A_Resolved_Mean"], clin["Plaque_8A_Resolved_Mean"],
        s=110 + clin["Phase3_ARIA_E_pct"] * 7.5,
        c=clin["Phase3_ARIA_E_pct"], cmap="YlOrRd", vmin=0, vmax=38,
        edgecolor="#1E293B", linewidth=1.1, zorder=4
    )
    ax1.scatter([0.0], [prop["Plaque_8A_Resolved_Mean"]], s=300, marker="*",
                color=C_VHH, edgecolor="#0F172A", linewidth=1.1, zorder=5)

    offsets = {
        "Aducanumab":   (4, -22),
        "Donanemab":    (-36, -10),
        "Bapineuzumab": (-32, 16),
        "Lecanemab":    (-36, -6),
        "Gantenerumab": (-28, -22),
        "Solanezumab":  (-10, -24),
        "Crenezumab":   (-18, 16),
    }
    for _, r in clin.iterrows():
        dx, dy = offsets[r["Antibody"]]
        ax1.annotate(f"{r['Antibody']} ({r['Phase3_ARIA_E_pct']:.1f}%)",
                     xy=(r["CAA_8A_Resolved_Mean"], r["Plaque_8A_Resolved_Mean"]),
                     xytext=(r["CAA_8A_Resolved_Mean"] + dx, r["Plaque_8A_Resolved_Mean"] + dy),
                     fontsize=8.6, fontweight="bold", color="#1E293B",
                     arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.8))

    ax1.annotate("V40–I41–A42 Gate\n(101.9 Å²/res plaque;\nI41–A42 absent in Aβ40)",
                 xy=(0.0, prop["Plaque_8A_Resolved_Mean"]), xytext=(8, 138),
                 fontsize=8.8, fontweight="bold", color=C_VHH,
                 arrowprops=dict(arrowstyle="->", color=C_VHH, lw=1.3))

    cbar = fig.colorbar(sc, ax=ax1, fraction=0.036, pad=0.02)
    cbar.set_label("Published Phase 3 ARIA-E (%)", fontsize=9.5)
    ax1.set_xlim(-10, 135)
    ax1.set_ylim(25, 234)
    ax1.set_xlabel("Multi-Layer CAA Aβ40 Exposure at 8.0 Å (Å²/res, 8QN7 excl.)")
    ax1.set_ylabel("Plaque Aβ42 Exposure at 8.0 Å (Å²/res)")
    ax1.set_title("A. Clinical Phase 3 Epitope Quadrant Map (960-pt)")

    # Panel B: Scale-Free Accessible Fraction f (8.0 A) Bar Comparison (Plaque vs Multi-Layer CAA)
    names = list(df["Antibody"])
    y = np.arange(len(names))
    h = 0.36
    p_f = df["Plaque_Frac_8A_Mean"].fillna(0).values * 100.0
    v_f = df["CAA_Frac_8A_Mean"].fillna(0).values * 100.0
    ax2.barh(y - h/2, p_f, height=h, color=C_PLAQUE, label="Plaque Aβ42 (4 multi-layer folds)")
    ax2.barh(y + h/2, v_f, height=h, color=C_CAA, label="CAA Aβ40 (4 multi-layer folds, 8QN7 excl.)")
    ax2.text(0.15, len(names) - 1 + h/2, "Seq-absent (I41–A42) / Unresolved (V40)",
             va="center", fontsize=8.4, color=C_VHH, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=9.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Scale-Free Accessible Fraction f at 8.0 Å (%)")
    ax2.set_title("B. Scale-Free Exposure Fraction f (Plaque vs. CAA)")
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_2_Clinical_Phase3_Quadrant_MultiLayer.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    """Figure 3: Kober 2016 + Perera 2026 TREM2 Ectodomain Mapping."""
    df_k = pd.read_csv(RES / "kober2016_trem2_epitope_mapping.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.18, 1.0]})

    y = np.arange(len(df_k))
    h = 0.38
    ax1.barh(y - h/2, df_k["SASA_5UD7_1.4A"], height=h, color="#94A3B8", label="1.4 Å (Water probe)")
    ax1.barh(y + h/2, df_k["SASA_5UD7_5.0A"], height=h, color=C_PLAQUE, label="5.0 Å (Macromolecular/VHH probe)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r['Kober2016_Mutant']} ({r['Structural_Region']})" for _, r in df_k.iterrows()], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("TREM2 Ectodomain SASA on PDB:5UD7 (Å²)")
    ax1.set_title("A. Kober (2016) & Perera (2026) Surface Architecture")
    ax1.legend(frameon=True, fontsize=8.6, loc="lower right")

    r47_idx = df_k.index[df_k["ResID"] == 47][0]
    ax1.annotate("R47 recessed at 5.0 Å (0.0 Å²)", xy=(55, r47_idx), xytext=(110, r47_idx + 0.15),
                 arrowprops=dict(arrowstyle="->", color=C_CAA, lw=1.2), fontsize=8.5, color=C_CAA, fontweight="bold")
    ax1.axhspan(8.5, 13.5, color="#FEF3C7", alpha=0.45, zorder=0)
    ax1.set_xlim(0, 325)
    ax1.text(320, 11.2, "ApoE3-Binding\nHydrophobic Apex\n(Perera 2026 XL-MS)", fontsize=8.3,
             color="#92400E", fontweight="bold", ha="right", va="center")

    active = df_k[(df_k["Occ_7Q4B_Plaque_pct"] > 0) | (df_k["Occ_7Q4M_Plaque_pct"] > 0) |
                  (df_k["Occ_8QN6_CAA_pct"] > 0) | (df_k["Occ_8FF2_CAA_pct"] > 0)].copy()
    mat = active[["Occ_7Q4B_Plaque_pct", "Occ_7Q4M_Plaque_pct", "Occ_8QN6_CAA_pct", "Occ_8FF2_CAA_pct"]].values
    im = ax2.imshow(mat, aspect="auto", cmap="OrRd", vmin=0, vmax=100)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax2.text(j, i, f"{v:.0f}%" if v > 0 else "–", ha="center", va="center",
                     color="white" if v >= 60 else "#1E293B", fontsize=9.5, fontweight="bold" if v >= 50 else "normal")
    ax2.set_yticks(range(len(active)))
    ax2.set_yticklabels([f"{r['WT_Res']}{r['ResID']} ({r['Structural_Region']})" for _, r in active.iterrows()], fontsize=9.2)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(["7Q4B\n(Plaque I)", "7Q4M\n(Plaque II)", "8QN6\n(CAA 2)", "8FF2\n(CAA MC)"])
    ax2.axvline(1.5, color="#1E293B", lw=1.8, ls="--")
    ax2.set_title("B. Shared Amyloid-Facing Basic/Rim Contact Belt")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)
    cbar.set_label("Exploratory MD Contact Occupancy (%)", fontsize=9.5)

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_3_Kober2016_Perera2026_TREM2_Map.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4():
    """Figure 4: Exploratory 200 ps OBC2 Pose Clusters & 7Q4M vs 8FF2 Decomposition."""
    df64 = pd.read_csv(OUT / "trem2_seated_results" / "trem2_seated_raw_64rep.csv")
    dfrep = pd.read_csv(OUT / "trem2_rep_results" / "trem2_replication_7q4m_8ff2_raw.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    groups = [
        ("TREM2_WT", "7Q4B", "WT\n7Q4B", C_PLAQUE),
        ("TREM2_WT", "8QN6", "WT\n8QN6", C_CAA),
        ("TREM2_R47H", "7Q4B", "R47H\n7Q4B", C_PLAQUE),
        ("TREM2_R47H", "8QN6", "R47H\n8QN6", C_CAA),
        ("TREM2_R62A_R76A", "7Q4B", "R62A/76A\n7Q4B", C_PLAQUE),
        ("TREM2_R62A_R76A", "8QN6", "R62A/76A\n8QN6", C_CAA),
        ("TREM2_W44S_L71S_F74S", "7Q4B", "3S-Apex\n7Q4B", C_PLAQUE),
        ("TREM2_W44S_L71S_F74S", "8QN6", "3S-Apex\n8QN6", C_CAA),
    ]
    rng = np.random.default_rng(42)
    xs = np.arange(len(groups))
    for i, (var, fib, lab, col) in enumerate(groups):
        vals = df64[(df64["Variant"] == var) & (df64["Fibril"] == fib)]["dG_kcal_mol"].values
        ax1.scatter(i + rng.uniform(-0.14, 0.14, size=len(vals)), vals, color=col, alpha=0.85, s=42, edgecolor="white", lw=0.6, zorder=3)
        med = np.median(vals); q25, q75 = np.percentile(vals, [25, 75])
        ax1.plot([i - 0.24, i + 0.24], [med, med], color="#0F172A", lw=2.5, zorder=4)
        ax1.plot([i, i], [q25, q75], color="#0F172A", lw=1.6, zorder=4)

    ax1.axhspan(-102, -70, color="#EFF6FF", alpha=0.6, zorder=0)
    ax1.axhline(-70, color="#94A3B8", ls=":", lw=1.1)
    ax1.axhline(-55, color="#94A3B8", ls=":", lw=1.1)
    ax1.text(7.45, -92, "Deep basin (≤ −70)", fontsize=8.4, color=C_PLAQUE, ha="right")
    ax1.text(7.45, -62.5, "Intermediate", fontsize=8.4, color=C_GRAY, ha="right")
    ax1.text(7.45, -43, "Peripheral (> −55)", fontsize=8.4, color=C_CAA, ha="right")
    ax1.annotate("1 rep: 80% bound (−1.0)", xy=(1.0, -1.0), xytext=(1.6, 7.0),
                 arrowprops=dict(arrowstyle="->", color=C_CAA, lw=1.1), fontsize=8.4, color=C_CAA)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([g[2] for g in groups], fontsize=8.6)
    ax1.set_ylabel("Exploratory OBC2 ΔH_MM-GBSA (kcal/mol)")
    ax1.set_ylim(-104, 15)
    ax1.set_title("A. Exploratory 200 ps OBC2 Pose Clusters (Median & IQR)")
    ax1.legend(handles=[mpatches.Patch(color=C_PLAQUE, label="Plaque Aβ42 (7Q4B)"),
                        mpatches.Patch(color=C_CAA, label="Vascular CAA Aβ40 (8QN6)")], frameon=True, fontsize=8.6, loc="lower left")

    cats = ["Total ΔH", "vdW (Shape)", "Elec + GB"]
    x2 = np.arange(len(cats)); w = 0.34
    m7 = [dfrep[dfrep["Fibril"]=="7Q4M"][c].median() for c in ("dG_total", "dG_vdW", "dG_elec_GB")]
    m8 = [dfrep[dfrep["Fibril"]=="8FF2"][c].median() for c in ("dG_total", "dG_vdW", "dG_elec_GB")]
    iqr7 = [(dfrep[dfrep["Fibril"]=="7Q4M"][c].quantile(0.75) - dfrep[dfrep["Fibril"]=="7Q4M"][c].quantile(0.25))/2 for c in ("dG_total", "dG_vdW", "dG_elec_GB")]
    iqr8 = [(dfrep[dfrep["Fibril"]=="8FF2"][c].quantile(0.75) - dfrep[dfrep["Fibril"]=="8FF2"][c].quantile(0.25))/2 for c in ("dG_total", "dG_vdW", "dG_elec_GB")]

    ax2.bar(x2 - w/2, m7, width=w, yerr=iqr7, capsize=4, color=C_TYPE2, edgecolor="#1E293B", lw=0.8, label="7Q4M (Type II Plaque)")
    ax2.bar(x2 + w/2, m8, width=w, yerr=iqr8, capsize=4, color=C_CAA, edgecolor="#1E293B", lw=0.8, label="8FF2 (CAA Aβ40)")
    ax2.axhline(0, color="#1E293B", lw=1.1)
    for idx in range(len(cats)):
        y7 = m7[idx] + iqr7[idx] + 1.8 if m7[idx] >= 0 else m7[idx] - iqr7[idx] - 3.6
        y8 = m8[idx] + iqr8[idx] + 1.8 if m8[idx] >= 0 else m8[idx] - iqr8[idx] - 3.6
        ax2.text(x2[idx] - w/2, y7, f"{m7[idx]:+.1f}", ha="center", fontsize=8.8, fontweight="bold", color=C_PLAQUE)
        ax2.text(x2[idx] + w/2, y8, f"{m8[idx]:+.1f}", ha="center", fontsize=8.8, fontweight="bold", color=C_CAA)

    ax2.set_xticks(x2); ax2.set_xticklabels(cats)
    ax2.set_ylabel("Median OBC2 Enthalpy Component (kcal/mol)")
    ax2.set_ylim(-48, 28)
    ax2.set_title("B. Independent Polymorph Screen: 7Q4M vs. 8FF2")
    ax2.legend(frameon=True, fontsize=8.6, loc="lower left")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_4_Exploratory_MD_PoseClusters_and_Decomp.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5():
    """Figure 5: Steric ApoE Corona Occlusion & Engineered VHH Blueprint (resolving natural TREM2 paradox)."""
    df_sc = pd.read_csv(RES / "steric_corona_occlusion_analysis.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.05, 1.25]})

    tc = df_sc["Corona_Thickness_A"].values
    ax1.plot(tc, df_sc["VHH_CDR3_Clearance_A"], color=C_VHH, marker="o", lw=2.5, label="Compact VHH (~16 Å CDR3 reach)")
    ax1.plot(tc, df_sc["IgG_Fab_Clearance_A"], color=C_PLAQUE, marker="s", lw=2.2, ls="--", label="Conventional IgG Fab (~10 Å reach)")
    ax1.plot(tc, df_sc["TREM2_Direct_Clearance_A"], color=C_CAA, marker="^", lw=2.2, ls=":", label="Direct TREM2 Ectodomain (~8 Å reach)")
    ax1.axhline(0, color="#0F172A", lw=1.2)
    ax1.axvspan(15, 30, color="#FEE2E2", alpha=0.55, zorder=0)
    ax1.text(22.5, 13.5, "Mature ApoE Corona (15–30 Å):\nNatural TREM2 Binds ApoE Apex;\nDirect Fibril Contact Occluded",
             color="#991B1B", fontsize=8.5, fontweight="bold", ha="center", va="top")
    ax1.fill_between(tc, 0, -30, color="#F1F5F9", alpha=0.5, zorder=0)
    ax1.text(25.5, -26.0, "Occluded zone\n(requires corona gaps)", color=C_GRAY, fontsize=8.5, ha="center")
    ax1.set_xlabel("ApoE / Phospholipid Corona Thickness (Å)")
    ax1.set_ylabel("Radial Steric Clearance to Fibril Surface (Å)")
    ax1.set_ylim(-29, 19); ax1.set_xlim(0, 35)
    ax1.set_title("A. Steric Corona Occlusion Across Engagement Modalities")
    ax1.legend(frameon=True, fontsize=8.4, loc="lower left")

    ax2.axis("off"); ax2.set_xlim(0, 10); ax2.set_ylim(0, 10)
    ax2.set_title("B. Imposing Engineered Plaque Selectivity via V40–I41–A42 Gate", pad=8)

    b1 = mpatches.FancyBboxPatch((0.25, 5.45), 9.5, 3.8, boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C_CAA, lw=1.7)
    ax2.add_patch(b1)
    ax2.text(5.0, 8.70, "1. Physiological TREM2 & Pan-TREM2 Agonists (AL002)", color="#991B1B", fontsize=9.8, fontweight="bold", ha="center")
    ax2.text(0.55, 7.65, "• Natural TREM2 senses the ApoE corona via its hydrophobic apex (Perera 2026)", fontsize=8.8, color="#1E293B")
    ax2.text(0.55, 6.75, "• Pan-TREM2 agonists cross-link TREM2 on CAA vessels without isoform gating", fontsize=8.8, color="#1E293B")
    ax2.text(0.55, 5.85, "• Outcome: Perivascular macrophage activation & ARIA without clinical benefit", fontsize=8.8, color="#991B1B", fontweight="bold")

    b2 = mpatches.FancyBboxPatch((0.25, 0.45), 9.5, 4.4, boxstyle="round,pad=0.25", fc="#F0FDFA", ec=C_VHH, lw=1.7)
    ax2.add_patch(b2)
    ax2.text(5.0, 4.30, "2. Engineered V40–I41–A42-Gated VHH Bispecific (Imposed Gate)", color="#115E59", fontsize=9.8, fontweight="bold", ha="center")
    ax2.text(0.55, 3.35, "• Imposes artificial selectivity: V40 (4/4 plaques) + sequence-restricted I41–A42", fontsize=8.8, color="#1E293B")
    ax2.text(0.55, 2.45, "• Spares CAA Aβ40 (0/4 multi-layer stacks resolve V40; I41–A42 absent by seq.)", fontsize=8.8, color="#1E293B")
    ax2.text(0.55, 1.55, "• Leaves TREM2 ApoE-binding apex untouched; compact VHH (~25 Å footprint)", fontsize=8.8, color="#1E293B")
    ax2.text(0.75, 0.82, "targets nascent / fenestrated plaque margins where ApoE coats are sparse", fontsize=8.8, color="#115E59", fontweight="bold")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_5_Steric_Corona_and_Engineered_VHH_Blueprint.png", bbox_inches="tight")
    plt.close(fig)


def make_graphical_abstract():
    """Elsevier JMGM Graphical Abstract (5.5 x 2.5 in @ 300 DPI)."""
    fig, ax = plt.subplots(figsize=(5.5, 2.5), dpi=300)
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.4)
    ax.text(5.0, 5.0, "960-Point Multi-Probe Cryo-EM Audit (9 Patient Aβ Fibrils) + Clinical Quadrant Map",
            fontsize=8.2, fontweight="bold", ha="center", color="#0F172A")

    p1 = mpatches.FancyBboxPatch((0.2, 1.45), 4.5, 3.05, boxstyle="round,pad=0.16", fc="#EFF6FF", ec=C_PLAQUE, lw=1.4)
    ax.add_patch(p1)
    ax.text(2.45, 4.10, "Parenchymal Plaque Aβ42 (n = 4)", fontsize=7.6, fontweight="bold", ha="center", color=C_PLAQUE)
    ax.text(2.45, 3.30, "V40–I41–A42 Gate", fontsize=8.4, fontweight="bold", ha="center", color="#B45309")
    ax.text(2.45, 2.55, "V40 exposed 4/4 | A42 exposed 3/4", fontsize=7.0, ha="center", color="#1E293B")
    ax.text(2.45, 1.85, "→ Unoccupied Low-CAA Quadrant", fontsize=7.2, fontweight="bold", ha="center", color=C_VHH)

    p2 = mpatches.FancyBboxPatch((5.3, 1.45), 4.5, 3.05, boxstyle="round,pad=0.16", fc="#FEF2F2", ec=C_CAA, lw=1.4)
    ax.add_patch(p2)
    ax.text(7.55, 4.10, "Multi-Layer CAA Aβ40 (n = 4)", fontsize=7.6, fontweight="bold", ha="center", color=C_CAA)
    ax.text(7.55, 3.30, "All 7 Phase 3 mAbs Hit CAA", fontsize=8.0, fontweight="bold", ha="center", color=C_CAA)
    ax.text(7.55, 2.55, "46–121 Å²/res | I41–A42 absent by seq.", fontsize=6.9, ha="center", color="#1E293B")
    ax.text(7.55, 1.85, "→ Spared by Engineered VHH Gate", fontsize=7.2, fontweight="bold", ha="center", color=C_VHH)

    p3 = mpatches.FancyBboxPatch((0.2, 0.16), 9.6, 1.02, boxstyle="round,pad=0.12", fc="#F8FAFC", ec="#64748B", lw=1.0)
    ax.add_patch(p3)
    ax.text(5.0, 0.67, "Physiological TREM2 senses ApoE corona (apex)\n→ Engineered VHH-TREM2 imposes plaque selectivity at nascent margins",
            fontsize=6.4, fontweight="bold", ha="center", va="center", color="#334155")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(FIG / "Graphical_Abstract_JMGM.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1(); make_fig2(); make_fig3(); make_fig4(); make_fig5(); make_graphical_abstract()
    print("Generated all 5 sequential JMGM figures + Graphical Abstract in", FIG)
