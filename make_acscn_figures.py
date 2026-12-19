"""
Generate 4 publication-grade 300-DPI figures + required ACS TOC Graphic (3.25 x 1.75 in)
for ACS Chemical Neuroscience. Zero text overlap, zero unphysical p-values or enthalpy ratios.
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
FIG = OUT / "figures_acscn"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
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
    df_per = pd.read_csv(RES / "nine_fibril_multiprobe_full_per_residue.csv")
    df_sum = pd.read_csv(RES / "nine_fibril_multiprobe_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Panel A: 9-fibril x 42-residue 5.0 A SASA heatmap
    order = ["7Q4B", "8EZD", "8EZE", "7Q4M", "8QN6", "8QN7", "8FF2", "8FF3", "8BG0"]
    labels = [
        "7Q4B (Plaque I)", "8EZD (Plaque)", "8EZE (Plaque*)", "7Q4M (Plaque II)",
        "8QN6 (CAA 2)", "8QN7 (CAA 3)", "8FF2 (CAA MC)", "8FF3 (CAA MC)", "8BG0 (CAA)"
    ]
    mat = np.zeros((len(order), 42))
    for i, pid in enumerate(order):
        sub = df_per[df_per["PDB"] == pid].set_index("ResID")
        for r in range(1, 43):
            mat[i, r - 1] = sub.loc[r, "SASA_5.0A"] if r in sub.index else 0.0

    im = ax1.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=240)
    ax1.axhline(3.5, color="#C0392B", lw=1.8, ls="--")
    # Highlight V40-I41-A42 triad and E3-D7 arm
    rect_c = mpatches.Rectangle((38.5, -0.48), 3.0, 8.96, fill=False, ec="#D97706", lw=2.0)
    rect_n = mpatches.Rectangle((1.5, -0.48), 5.0, 8.96, fill=False, ec="#C0392B", lw=1.6, ls=":")
    ax1.add_patch(rect_c)
    ax1.add_patch(rect_n)

    ax1.set_yticks(range(len(order)))
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xticks([0, 4, 9, 14, 19, 24, 29, 34, 39, 41])
    ax1.set_xticklabels(["1", "5", "10", "15", "20", "25", "30", "35", "40", "42"], fontsize=8.5)
    ax1.set_xlabel("Aβ Residue Number (1–42)")
    ax1.set_title("A. Macromolecular (5.0 Å) Epitope Exposure Across 9 Patient Fibrils", pad=22)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.032, pad=0.02)
    cbar.set_label("Interior-Chain SASA (Å², 5.0 Å probe)", fontsize=8.5)

    ax1.text(4.0, -0.62, "E3–D7\n(3/5 CAA + 8EZE)", color="#C0392B", fontsize=7.6, fontweight="bold", ha="center", va="bottom")
    ax1.text(40.0, -0.62, "V40–A42\n(Plaque-only)", color="#B45309", fontsize=7.6, fontweight="bold", ha="center", va="bottom")

    # Panel B: Multi-probe scaling of ALA42 vs VAL40 in 4 plaque fibrils
    probes = [1.4, 3.0, 5.0, 8.0]
    p_styles = {
        "7Q4B": (C_PLAQUE, "-", "o", "7Q4B (Type I)"),
        "8EZD": ("#0F766E", "-", "s", "8EZD (Plaque)"),
        "8EZE": ("#2563EB", "--", "^", "8EZE (Plaque)"),
        "7Q4M": (C_MUT, "-", "D", "7Q4M (Type II)"),
    }
    for pid, (col, ls, mk, lab) in p_styles.items():
        sub = df_per[(df_per["PDB"] == pid) & (df_per["ResID"] == 42)].iloc[0]
        vals42 = [sub[f"SASA_{p}A"] for p in probes]
        ax2.plot(probes, vals42, color=col, ls=ls, marker=mk, lw=2.0, ms=6, label=f"{lab} — ALA42")
    # Also plot 7Q4M VAL40 to show 4/4 rescue!
    sub40 = df_per[(df_per["PDB"] == "7Q4M") & (df_per["ResID"] == 40)].iloc[0]
    vals40 = [sub40[f"SASA_{p}A"] for p in probes]
    ax2.plot(probes, vals40, color=C_MUT, ls=":", marker="*", lw=2.2, ms=8.5, label="7Q4M (Type II) — VAL40")
    ax2.axhline(0, color=C_CAA, lw=1.2, ls="-.", alpha=0.7)
    ax2.text(5.2, 12, "All 5 CAA Aβ40 fibrils = 0.0 Å² (V40–A42 at ≥5.0 Å)", color=C_CAA, fontsize=7.8, fontweight="bold", ha="center")

    ax2.set_xticks(probes)
    ax2.set_xticklabels(["1.4 Å\n(Water)", "3.0 Å\n(Peptide)", "5.0 Å\n(VHH)", "8.0 Å\n(IgG Fab)"], fontsize=8.5)
    ax2.set_ylabel("Interior-Chain SASA (Å²)")
    ax2.set_ylim(-15, 415)
    ax2.set_title("B. Multi-Probe Scaling: ALA42 Burial vs. VAL40 Rescue")
    ax2.legend(frameon=True, fontsize=7.8, loc="upper left")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_1_NineFibril_MultiProbe_Landscape.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    df_k = pd.read_csv(RES / "kober2016_trem2_epitope_mapping.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: 5UD7 1.4 A vs 5.0 A SASA of Kober 2016 panel
    y = np.arange(len(df_k))
    h = 0.36
    ax1.barh(y - h/2, df_k["SASA_5UD7_1.4A"], height=h, color="#94A3B8", label="1.4 Å (Water probe)")
    ax1.barh(y + h/2, df_k["SASA_5UD7_5.0A"], height=h, color=C_PLAQUE, label="5.0 Å (Macromolecular/VHH probe)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r['Kober2016_Mutant']} ({r['Structural_Region']})" for _, r in df_k.iterrows()], fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("TREM2 Ectodomain SASA on PDB:5UD7 (Å²)")
    ax1.set_title("A. Kober et al. (2016) Mutagenesis Panel: 5UD7 Exposure")
    ax1.legend(frameon=True, fontsize=8.0, loc="lower right")
    # Annotate R47 recessed
    r47_idx = df_k.index[df_k["ResID"] == 47][0]
    ax1.annotate("R47 recessed at 5.0 Å (0.0 Å²)", xy=(52, r47_idx), xytext=(110, r47_idx + 0.15),
                 arrowprops=dict(arrowstyle="->", color=C_CAA, lw=1.1), fontsize=7.8, color=C_CAA, fontweight="bold")

    # Panel B: Exploratory MD contact occupancy heatmap for Kober residues with >0% contact
    active = df_k[(df_k["Occ_7Q4B_Plaque_pct"] > 0) | (df_k["Occ_7Q4M_Plaque_pct"] > 0) |
                  (df_k["Occ_8QN6_CAA_pct"] > 0) | (df_k["Occ_8FF2_CAA_pct"] > 0)].copy()
    mat = active[["Occ_7Q4B_Plaque_pct", "Occ_7Q4M_Plaque_pct", "Occ_8QN6_CAA_pct", "Occ_8FF2_CAA_pct"]].values
    im = ax2.imshow(mat, aspect="auto", cmap="OrRd", vmin=0, vmax=100)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax2.text(j, i, f"{v:.0f}%" if v > 0 else "–", ha="center", va="center",
                     color="white" if v >= 60 else "#1E293B", fontsize=8.8, fontweight="bold" if v >= 50 else "normal")
    ax2.set_yticks(range(len(active)))
    ax2.set_yticklabels([f"{r['WT_Res']}{r['ResID']} ({r['Structural_Region']})" for _, r in active.iterrows()], fontsize=8.6)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(["7Q4B\n(Plaque I)", "7Q4M\n(Plaque II)", "8QN6\n(CAA 2)", "8FF2\n(CAA MC)"], fontsize=8.6)
    ax2.axvline(1.5, color="#1E293B", lw=1.6, ls="--")
    ax2.set_title("B. Shared TREM2 Contact Belt Across Fibril Compartments")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)
    cbar.set_label("Exploratory MD Contact Occupancy (%)", fontsize=8.5)

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_2_Kober2016_TREM2_Epitope_Map.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    df64 = pd.read_csv(OUT / "trem2_seated_results" / "trem2_seated_raw_64rep.csv")
    dfrep = pd.read_csv(OUT / "trem2_rep_results" / "trem2_replication_7q4m_8ff2_raw.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel A: Strip + Median/IQR plot (NO p-values, NO affinity ratio)
    groups = [
        ("TREM2_WT", "7Q4B", "WT\n7Q4B", C_PLAQUE),
        ("TREM2_WT", "8QN6", "WT\n8QN6", C_CAA),
        ("TREM2_R47H", "7Q4B", "R47H\n7Q4B", C_PLAQUE),
        ("TREM2_R47H", "8QN6", "R47H\n8QN6", C_CAA),
        ("TREM2_R62A_R76A", "7Q4B", "R62A/R76A\n7Q4B", C_PLAQUE),
        ("TREM2_R62A_R76A", "8QN6", "R62A/R76A\n8QN6", C_CAA),
        ("TREM2_W44S_L71S_F74S", "7Q4B", "3S-Apex\n7Q4B", C_PLAQUE),
        ("TREM2_W44S_L71S_F74S", "8QN6", "3S-Apex\n8QN6", C_CAA),
    ]
    rng = np.random.default_rng(42)
    xs = np.arange(len(groups))
    for i, (var, fib, lab, col) in enumerate(groups):
        vals = df64[(df64["Variant"] == var) & (df64["Fibril"] == fib)]["dG_kcal_mol"].values
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax1.scatter(i + jit, vals, color=col, alpha=0.82, s=36, edgecolor="white", linewidth=0.5, zorder=3)
        med = np.median(vals)
        q25, q75 = np.percentile(vals, [25, 75])
        ax1.plot([i - 0.24, i + 0.24], [med, med], color="#0F172A", lw=2.3, zorder=4)
        ax1.plot([i, i], [q25, q75], color="#0F172A", lw=1.4, zorder=4)

    # Pose-cluster reference bands
    ax1.axhspan(-102, -70, color="#EFF6FF", alpha=0.6, zorder=0)
    ax1.axhline(-70, color="#94A3B8", ls=":", lw=1.0)
    ax1.axhline(-55, color="#94A3B8", ls=":", lw=1.0)
    ax1.text(7.45, -94, "Deep pose basin\n(≤ −70)", fontsize=7.5, color=C_PLAQUE, ha="right", va="center")
    ax1.text(7.45, -62.5, "Intermediate", fontsize=7.5, color=C_GRAY, ha="right", va="center")
    ax1.text(7.45, -43, "Peripheral basin\n(> −55)", fontsize=7.5, color=C_CAA, ha="right", va="center")

    # Annotate single 80%-bound outlier
    ax1.annotate("1 replicate: 80% bound\n(−1.0 kcal/mol)", xy=(1.0, -1.0), xytext=(1.55, 6.5),
                 arrowprops=dict(arrowstyle="->", color=C_CAA, lw=1.0), fontsize=7.4, color=C_CAA)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([g[2] for g in groups], fontsize=7.6)
    ax1.set_ylabel("Exploratory OBC2 ΔH_MM-GBSA (kcal/mol)")
    ax1.set_ylim(-104, 14)
    ax1.set_title("A. Exploratory 200 ps OBC2 Pose Clusters (Median & IQR, n = 8)")
    p1 = mpatches.Patch(color=C_PLAQUE, label="Plaque Aβ42 (7Q4B)")
    p2 = mpatches.Patch(color=C_CAA, label="Vascular CAA Aβ40 (8QN6)")
    ax1.legend(handles=[p1, p2], frameon=True, fontsize=8.0, loc="lower left")

    # Panel B: 7Q4M vs 8FF2 energy decomposition
    cats = ["Total ΔH", "vdW (Shape Fit)", "Elec + GB (Desolv.)"]
    x2 = np.arange(len(cats))
    w = 0.34
    m7 = [dfrep[dfrep["Fibril"]=="7Q4M"][c].median() for c in ("dG_total", "dG_vdW", "dG_elec_GB")]
    m8 = [dfrep[dfrep["Fibril"]=="8FF2"][c].median() for c in ("dG_total", "dG_vdW", "dG_elec_GB")]
    iqr7 = [(dfrep[dfrep["Fibril"]=="7Q4M"][c].quantile(0.75) - dfrep[dfrep["Fibril"]=="7Q4M"][c].quantile(0.25))/2 for c in ("dG_total", "dG_vdW", "dG_elec_GB")]
    iqr8 = [(dfrep[dfrep["Fibril"]=="8FF2"][c].quantile(0.75) - dfrep[dfrep["Fibril"]=="8FF2"][c].quantile(0.25))/2 for c in ("dG_total", "dG_vdW", "dG_elec_GB")]

    ax2.bar(x2 - w/2, m7, width=w, yerr=iqr7, capsize=4, color=C_TYPE2, edgecolor="#1E293B", lw=0.7, label="7Q4M (Type II Plaque; semi-buried ALA42)")
    ax2.bar(x2 + w/2, m8, width=w, yerr=iqr8, capsize=4, color=C_CAA, edgecolor="#1E293B", lw=0.7, label="8FF2 (Meningocortical CAA Aβ40)")
    ax2.axhline(0, color="#1E293B", lw=1.0)
    for idx in range(len(cats)):
        y7 = m7[idx] + iqr7[idx] + 1.6 if m7[idx] >= 0 else m7[idx] - iqr7[idx] - 3.2
        y8 = m8[idx] + iqr8[idx] + 1.6 if m8[idx] >= 0 else m8[idx] - iqr8[idx] - 3.2
        ax2.text(x2[idx] - w/2, y7, f"{m7[idx]:+.1f}", ha="center", fontsize=8.0, fontweight="bold", color=C_PLAQUE)
        ax2.text(x2[idx] + w/2, y8, f"{m8[idx]:+.1f}", ha="center", fontsize=8.0, fontweight="bold", color=C_CAA)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.6)
    ax2.set_ylabel("Median OBC2 Enthalpy Component (kcal/mol)")
    ax2.set_ylim(-48, 28)
    ax2.set_title("B. Independent Polymorph Screen: 7Q4M vs. 8FF2")
    ax2.legend(frameon=True, fontsize=7.6, loc="lower left")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_3_Exploratory_MD_PoseClusters_and_Decomp.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4():
    df_sc = pd.read_csv(RES / "steric_corona_occlusion_analysis.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Steric corona occlusion clearance
    tc = df_sc["Corona_Thickness_A"].values
    ax1.plot(tc, df_sc["VHH_CDR3_Clearance_A"], color=C_VHH, marker="o", lw=2.3, label="Compact Nanobody / VHH (~16 Å CDR3 reach)")
    ax1.plot(tc, df_sc["IgG_Fab_Clearance_A"], color=C_PLAQUE, marker="s", lw=2.1, ls="--", label="Conventional IgG Fab (~10 Å paratope reach)")
    ax1.plot(tc, df_sc["TREM2_Direct_Clearance_A"], color=C_CAA, marker="^", lw=2.1, ls=":", label="Direct TREM2 Ectodomain (~8 Å CDR reach)")
    ax1.axhline(0, color="#0F172A", lw=1.2)
    ax1.axvspan(15, 30, color="#FEE2E2", alpha=0.55, zorder=0)
    ax1.text(22.5, 12.5, "Mature ApoE/Lipid Corona\n(15–30 Å): Sterically Occludes\nAll Continuous-Coat Binders",
             color="#991B1B", fontsize=8.0, fontweight="bold", ha="center", va="top")
    ax1.fill_between(tc, 0, -30, color="#F1F5F9", alpha=0.5, zorder=0)
    ax1.text(26.0, -25.5, "Occluded zone\n(requires corona gaps)", color=C_GRAY, fontsize=7.8, ha="center")
    ax1.set_xlabel("ApoE / Phospholipid Corona Thickness (Å)")
    ax1.set_ylabel("Radial Steric Clearance to Fibril Surface (Å)")
    ax1.set_ylim(-29, 19)
    ax1.set_xlim(0, 35)
    ax1.set_title("A. Steric Occlusion by ApoE/Lipid Corona (Shared Constraint)")
    ax1.legend(frameon=True, fontsize=7.8, loc="lower left")

    # Panel B: Mechanistic & Therapeutic Design Blueprint
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.set_title("B. Compartment-Gated Bispecific Design vs. Pan-TREM2 Agonism", pad=8)

    # Box 1: Pan-TREM2 (INVOKE-2 failure mode)
    b1 = mpatches.FancyBboxPatch((0.3, 5.4), 9.4, 3.8, boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C_CAA, lw=1.6)
    ax2.add_patch(b1)
    ax2.text(5.0, 8.65, "1. Systemic Pan-TREM2 Agonist (e.g., AL002 / INVOKE-2)", color="#991B1B", fontsize=9.2, fontweight="bold", ha="center")
    ax2.text(0.65, 7.65, "• Cross-links TREM2 independent of Aβ isoform or anatomical location", fontsize=8.2, color="#1E293B")
    ax2.text(0.65, 6.75, "• Activates perivascular macrophages on CAA Aβ40 vessels (E3–D7 anchor)", fontsize=8.2, color="#1E293B")
    ax2.text(0.65, 5.85, "• Result: Vascular inflammation & ARIA without clinical benefit", fontsize=8.2, color="#991B1B", fontweight="bold")

    # Box 2: V40-I41-A42 Gated VHH Bispecific
    b2 = mpatches.FancyBboxPatch((0.3, 0.5), 9.4, 4.3, boxstyle="round,pad=0.25", fc="#F0FDFA", ec=C_VHH, lw=1.6)
    ax2.add_patch(b2)
    ax2.text(5.0, 4.25, "2. V40–I41–A42-Gated Compact VHH Bispecific TREM2 Engager", color="#115E59", fontsize=9.2, fontweight="bold", ha="center")
    ax2.text(0.65, 3.30, "• Plaque Gate: Targets C-terminal V40–I41–A42 triad (4/4 plaque folds via V40)", fontsize=8.2, color="#1E293B")
    ax2.text(0.65, 2.45, "• Vessel Sparing: 0/5 CAA Aβ40 polymorphs expose V40–A42 at ≥5.0 Å probe", fontsize=8.2, color="#1E293B")
    ax2.text(0.65, 1.60, "• Corona-Aware Format: Compact VHH (~25 Å footprint) targets nascent/sparse", fontsize=8.2, color="#1E293B")
    ax2.text(0.85, 0.90, "plaque margins where mature 15–30 Å ApoE coats are fenestrated", fontsize=8.2, color="#115E59", fontweight="bold")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_4_Steric_Corona_and_Bispecific_Design.png", bbox_inches="tight")
    plt.close(fig)


def make_toc_graphic():
    """Required ACS Chemical Neuroscience TOC Graphic: 3.25 x 1.75 in @ 300 DPI."""
    fig, ax = plt.subplots(figsize=(3.25, 1.75), dpi=300)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)

    ax.text(5.0, 4.95, "9 Patient Cryo-EM Aβ Fibrils (1.4–8.0 Å Multi-Probe Audit)",
            fontsize=6.8, fontweight="bold", ha="center", color="#0F172A")

    # Left box: Plaque Abeta42
    p_box = mpatches.FancyBboxPatch((0.25, 1.55), 4.4, 2.9, boxstyle="round,pad=0.18", fc="#EFF6FF", ec=C_PLAQUE, lw=1.2)
    ax.add_patch(p_box)
    ax.text(2.45, 4.05, "Parenchymal Plaque Aβ42", fontsize=6.4, fontweight="bold", ha="center", color=C_PLAQUE)
    ax.text(2.45, 3.25, "V40–I41–A42 Triad", fontsize=6.8, fontweight="bold", ha="center", color="#B45309")
    ax.text(2.45, 2.50, "4/4 folds (V40) | 3/4 (A42)", fontsize=5.8, ha="center", color="#1E293B")
    ax.text(2.45, 1.85, "→ Selective VHH-TREM2 Gate", fontsize=5.8, fontweight="bold", ha="center", color=C_VHH)

    # Right box: CAA Abeta40
    v_box = mpatches.FancyBboxPatch((5.35, 1.55), 4.4, 2.9, boxstyle="round,pad=0.18", fc="#FEF2F2", ec=C_CAA, lw=1.2)
    ax.add_patch(v_box)
    ax.text(7.55, 4.05, "Vascular CAA Aβ40", fontsize=6.4, fontweight="bold", ha="center", color=C_CAA)
    ax.text(7.55, 3.25, "0/5 Expose V40–A42", fontsize=6.8, fontweight="bold", ha="center", color=C_CAA)
    ax.text(7.55, 2.50, "E3–D7 arm (3/5 CAA + 8EZE)", fontsize=5.6, ha="center", color="#1E293B")
    ax.text(7.55, 1.85, "→ Spared by Triad Gate", fontsize=5.8, fontweight="bold", ha="center", color=C_VHH)

    # Bottom banner: Corona constraint
    c_box = mpatches.FancyBboxPatch((0.25, 0.22), 9.5, 1.02, boxstyle="round,pad=0.12", fc="#F8FAFC", ec="#64748B", lw=0.9)
    ax.add_patch(c_box)
    ax.text(5.0, 0.73, "Steric Constraint: 15–30 Å ApoE Corona Occludes Direct Binders\n→ Target Nascent / Corona-Sparse Plaque Margins",
            fontsize=5.0, fontweight="bold", ha="center", va="center", color="#334155")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(FIG / "TOC_Graphic_ACS_Chem_Neurosci.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_toc_graphic()
    print("Generated all 4 figures + TOC Graphic in", FIG)
