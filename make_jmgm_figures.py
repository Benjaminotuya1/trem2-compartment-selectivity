"""
Generate 5 sequential, print-legible (>=10.5 pt base font) 300-DPI figures + Graphical Abstract
for Path B Journal of Molecular Graphics and Modelling (JMGM) manuscript:
  Thesis: No static interior-rung Abeta fibril epitope cleanly separates parenchymal Abeta42 plaques
  from vascular CAA Abeta40 across patient cryo-EM polymorphs (and fibril-end / single-chain artifacts
  create false-positive gates); selectivity must therefore be engineered via format, fibril-end/protofibril
  targeting, and ApoE-apex-sparing delivery rather than static linear epitope choice.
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
    cmap.set_bad(color="#E2E8F0")
    im = ax1.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=0.030)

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
    ax1.set_title("A. Interior Z-Rung Scale-Free Fraction f (5.0 Å, 960-pt)", pad=22)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.032, pad=0.02)
    cbar.set_label("Accessible Fraction f (0–1, 5.0 Å)", fontsize=9.5)
    ax1.text(40.0, -0.62, "V40–A42\n(Buried/Partial)", color="#B45309", fontsize=8.4, fontweight="bold", ha="center", va="bottom")

    # Panel B: Interior-rung ALA42 & VAL40 SASA at 1.4 A vs 5.0 A (showing burial in true interior rungs!)
    fibrils_b = ["7Q4B\n(Plq I)", "7Q4M\n(Plq II)", "8EZD\n(Plq)", "8EZE\n(Plq)", "8BG0\n(CAA)"]
    x = np.arange(len(fibrils_b))
    w = 0.20
    sub_b = df_sum.set_index("PDB").loc[["7Q4B", "7Q4M", "8EZD", "8EZE", "8BG0"]]
    v40_14 = sub_b["V40_SASA_1.4A"].fillna(0).values
    v40_50 = sub_b["V40_SASA_5.0A"].fillna(0).values
    a42_14 = sub_b["A42_SASA_1.4A"].fillna(0).values
    a42_50 = sub_b["A42_SASA_5.0A"].fillna(0).values

    ax2.bar(x - 1.5*w, v40_14, width=w, color="#93C5FD", edgecolor="#1E293B", lw=0.6, label="VAL40 (1.4 Å water)")
    ax2.bar(x - 0.5*w, v40_50, width=w, color=C_PLAQUE, edgecolor="#1E293B", lw=0.6, label="VAL40 (5.0 Å VHH)")
    ax2.bar(x + 0.5*w, a42_14, width=w, color="#FCD34D", edgecolor="#1E293B", lw=0.6, label="ALA42 (1.4 Å water)")
    ax2.bar(x + 1.5*w, a42_50, width=w, color=C_MUT, edgecolor="#1E293B", lw=0.6, label="ALA42 (5.0 Å VHH)")
    ax2.text(4 + 1.0*w, 4.0, "Seq.\nabs.", fontsize=8.0, color=C_CAA, fontweight="bold", ha="center")

    ax2.set_xticks(x); ax2.set_xticklabels(fibrils_b, fontsize=9.0)
    ax2.set_ylabel("Interior Z-Rung SASA (Å², 960-pt)")
    ax2.set_ylim(0, 82)
    ax2.set_title("B. Interior Z-Rung Burial: No Universal C-Term Gate")
    ax2.legend(frameon=True, fontsize=8.2, loc="upper left")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_1_NineFibril_960pt_Landscape.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    """Figure 2: Multi-Layer Interior Z-Rung Clinical Antibody Audit at 5.0 A (clean dynamic range, no star at zero)."""
    df = pd.read_csv(RES / "clinical_antibody_quadrant_multilayer_960pt.csv")
    clin = df.dropna(subset=["Phase3_ARIA_E_pct"]).copy()
    prop = df[df["Phase3_ARIA_E_pct"].isna()].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.18, 1.05]})

    # Panel A: 5.0 A Multi-Layer Interior-Rung SASA (Plaque vs CAA) for all 7 Phase 3 clinical mAbs
    ax1.axvspan(12, 52, ymin=0.0, ymax=1.0, color="#FEF2F2", alpha=0.55, zorder=0)
    ax1.text(32, 69, "All 7 Clinical Phase 3 mAbs\nExpose Multi-Layer CAA Interior Rungs",
             color="#991B1B", fontsize=8.8, fontweight="bold", ha="center", va="top")

    sc = ax1.scatter(
        clin["CAA_5A_Resolved_Mean"], clin["Plaque_5A_Resolved_Mean"],
        s=110 + clin["Phase3_ARIA_E_pct"] * 7.5,
        c=clin["Phase3_ARIA_E_pct"], cmap="YlOrRd", vmin=0, vmax=38,
        edgecolor="#1E293B", linewidth=1.1, zorder=4
    )
    # Plot V40-I41-A42 honestly as open diamond at exact 8BG0 V40=0.0 (n=1 resolved) & low plaque interior exposure!
    ax1.scatter([0.0], [prop["Plaque_5A_Resolved_Mean"]], s=180, marker="D",
                facecolor="white", edgecolor=C_VHH, linewidth=2.0, zorder=5)
    ax1.annotate(f"V40–I41–A42\n(Plaque: {prop['Plaque_5A_Resolved_Mean']:.1f} Å²/res;\n8BG0 V40=0.0, 4/5 unres.)",
                 xy=(0.0, prop["Plaque_5A_Resolved_Mean"]), xytext=(-2.0, 58.0),
                 fontsize=8.0, fontweight="bold", color=C_VHH,
                 arrowprops=dict(arrowstyle="->", color=C_VHH, lw=1.3))

    offsets = {
        "Aducanumab":   (3, -8),
        "Donanemab":    (-16, -9),
        "Bapineuzumab": (3, 7),
        "Lecanemab":    (4, 5),
        "Gantenerumab": (4, 5),
        "Solanezumab":  (-11, -8),
        "Crenezumab":   (-15, 7),
    }
    for _, r in clin.iterrows():
        dx, dy = offsets[r["Antibody"]]
        ax1.annotate(f"{r['Antibody']} ({r['Phase3_ARIA_E_pct']:.1f}%)",
                     xy=(r["CAA_5A_Resolved_Mean"], r["Plaque_5A_Resolved_Mean"]),
                     xytext=(r["CAA_5A_Resolved_Mean"] + dx, r["Plaque_5A_Resolved_Mean"] + dy),
                     fontsize=8.3, fontweight="bold", color="#1E293B",
                     arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.8))

    cbar = fig.colorbar(sc, ax=ax1, fraction=0.036, pad=0.02)
    cbar.set_label("Published Phase 3 ARIA-E (%)", fontsize=9.5)
    ax1.set_xlim(-3, 52)
    ax1.set_ylim(0, 74)
    ax1.set_xlabel("Multi-Layer CAA Interior-Rung Exposure at 5.0 Å (Å²/res)")
    ax1.set_ylabel("Plaque Interior-Rung Exposure at 5.0 Å (Å²/res)")
    ax1.set_title("A. Interior-Rung Clinical Phase 3 Audit (5.0 Å, 8QN7 excl.)")

    # Panel B: Scale-Free Fraction f at 5.0 A (%) — clean dynamic range!
    names = list(df["Antibody"])
    y = np.arange(len(names))
    h = 0.36
    p_f = df["Plaque_Frac_5A_Mean"].fillna(0).values * 100.0
    v_f = df["CAA_Frac_5A_Mean"].fillna(0).values * 100.0
    ax2.barh(y - h/2, p_f, height=h, color=C_PLAQUE, label="Plaque Aβ42 (4 multi-layer interior rungs)")
    ax2.barh(y + h/2, v_f, height=h, color=C_CAA, label="CAA Aβ40 (4 multi-layer rungs, 8QN7 excl.)")
    ax2.text(0.06, len(names) - 1 + h/2, "0.0% in 8BG0 (n=1); 4/5 unres.; I41–A42 seq-abs.",
             va="center", fontsize=7.9, color=C_VHH, fontweight="bold")
    ax2.set_yticks(y); ax2.set_yticklabels(names, fontsize=9.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Scale-Free Accessible Fraction f at 5.0 Å (%)")
    ax2.set_title("B. Interior-Rung Accessible Fraction f (5.0 Å)")
    ax2.legend(frameon=True, fontsize=8.3, loc="upper right")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_2_Clinical_Phase3_Quadrant_MultiLayer.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    """Figure 3: Kober 2016 + Perera 2026 TREM2 Ectodomain Mapping (unchanged clean layout)."""
    df_k = pd.read_csv(RES / "kober2016_trem2_epitope_mapping.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.18, 1.0]})

    y = np.arange(len(df_k)); h = 0.38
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
    """Figure 4: Exploratory 200 ps OBC2 Pose Clusters & 7Q4M vs 8FF2 Decomposition (whole-number labels)."""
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
    ax1.annotate("1 rep: 80% bound (−1)", xy=(1.0, -1.0), xytext=(1.6, 7.0),
                 arrowprops=dict(arrowstyle="->", color=C_CAA, lw=1.1), fontsize=8.4, color=C_CAA)

    ax1.set_xticks(xs); ax1.set_xticklabels([g[2] for g in groups], fontsize=8.6)
    ax1.set_ylabel("Exploratory OBC2 ΔH_MM-GBSA (kcal/mol)")
    ax1.set_ylim(-104, 15)
    ax1.set_title("A. Exploratory 200 ps OBC2 Pose Clusters (Median & IQR)")
    ax1.legend(handles=[mpatches.Patch(color=C_PLAQUE, label="Plaque Aβ42 (7Q4B)"),
                        mpatches.Patch(color=C_CAA, label="Vascular CAA Aβ40 (8QN6)")], frameon=True, fontsize=8.6, loc="lower left")

    cats = ["Total ΔH", "vdW (Shape)", "Elec + GB"]
    x2 = np.arange(len(cats)); w = 0.34
    m7 = [round(dfrep[dfrep["Fibril"]=="7Q4M"][c].median()) for c in ("dG_total", "dG_vdW", "dG_elec_GB")]
    m8 = [round(dfrep[dfrep["Fibril"]=="8FF2"][c].median()) for c in ("dG_total", "dG_vdW", "dG_elec_GB")]
    iqr7 = [(dfrep[dfrep["Fibril"]=="7Q4M"][c].quantile(0.75) - dfrep[dfrep["Fibril"]=="7Q4M"][c].quantile(0.25))/2 for c in ("dG_total", "dG_vdW", "dG_elec_GB")]
    iqr8 = [(dfrep[dfrep["Fibril"]=="8FF2"][c].quantile(0.75) - dfrep[dfrep["Fibril"]=="8FF2"][c].quantile(0.25))/2 for c in ("dG_total", "dG_vdW", "dG_elec_GB")]

    ax2.bar(x2 - w/2, m7, width=w, yerr=iqr7, capsize=4, color=C_TYPE2, edgecolor="#1E293B", lw=0.8, label="7Q4M (Type II Plaque)")
    ax2.bar(x2 + w/2, m8, width=w, yerr=iqr8, capsize=4, color=C_CAA, edgecolor="#1E293B", lw=0.8, label="8FF2 (CAA Aβ40)")
    ax2.axhline(0, color="#1E293B", lw=1.1)
    for idx in range(len(cats)):
        y7 = m7[idx] + iqr7[idx] + 1.8 if m7[idx] >= 0 else m7[idx] - iqr7[idx] - 3.6
        y8 = m8[idx] + iqr8[idx] + 1.8 if m8[idx] >= 0 else m8[idx] - iqr8[idx] - 3.6
        ax2.text(x2[idx] - w/2, y7, f"{m7[idx]:+d}", ha="center", fontsize=9.0, fontweight="bold", color=C_PLAQUE)
        ax2.text(x2[idx] + w/2, y8, f"{m8[idx]:+d}", ha="center", fontsize=9.0, fontweight="bold", color=C_CAA)

    ax2.set_xticks(x2); ax2.set_xticklabels(cats)
    ax2.set_ylabel("Median OBC2 Enthalpy Component (kcal/mol)")
    ax2.set_ylim(-48, 28)
    ax2.set_title("B. Independent Polymorph Screen: 7Q4M vs. 8FF2")
    ax2.legend(frameon=True, fontsize=8.6, loc="lower left")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_4_Exploratory_MD_PoseClusters_and_Decomp.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5():
    """Figure 5: Path B Steric Corona Occlusion & Format/Geometry Engineering Blueprint."""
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
    ax2.set_title("B. Path B Design Rules: Format & Geometry Over Linear Epitopes", pad=8)

    b1 = mpatches.FancyBboxPatch((0.25, 5.45), 9.5, 3.8, boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C_CAA, lw=1.7)
    ax2.add_patch(b1)
    ax2.text(5.0, 8.70, "1. Why Static Linear Epitope Gating Fails Across Patient Folds", color="#991B1B", fontsize=9.6, fontweight="bold", ha="center")
    ax2.text(0.55, 7.65, "• Interior-rung VAL40 is buried (0.0 Å² at 5 Å) in 3/4 plaques & CAA 8BG0", fontsize=8.7, color="#1E293B")
    ax2.text(0.55, 6.75, "• ALA42 is buried in Type II plaque 7Q4M (0.0 Å²); E3–D7 is not CAA-exclusive", fontsize=8.7, color="#1E293B")
    ax2.text(0.55, 5.85, "• All 7 Phase 3 clinical mAbs engage multi-layer CAA interior rungs", fontsize=8.7, color="#991B1B", fontweight="bold")

    b2 = mpatches.FancyBboxPatch((0.25, 0.45), 9.5, 4.4, boxstyle="round,pad=0.25", fc="#F0FDFA", ec=C_VHH, lw=1.7)
    ax2.add_patch(b2)
    ax2.text(5.0, 4.30, "2. Structurally Viable Compartment-Selective Engineering", color="#115E59", fontsize=9.6, fontweight="bold", ha="center")
    ax2.text(0.55, 3.35, "• Fibril-End / Protofibril Targeting: Exploits exposed growing tips where C-term", fontsize=8.7, color="#1E293B")
    ax2.text(0.75, 2.65, "residues (A42) are unoccluded before mature ApoE corona deposition", fontsize=8.7, color="#1E293B")
    ax2.text(0.55, 1.80, "• Apex-Sparing TREM2 Engagement: Leaves Perera (2026) ApoE-binding apex intact", fontsize=8.7, color="#1E293B")
    ax2.text(0.55, 0.95, "• Format & Delivery Gating: Compact VHH + parenchymal BBB shuttle", fontsize=8.7, color="#115E59", fontweight="bold")

    fig.tight_layout(pad=1.5)
    fig.savefig(FIG / "Figure_5_Steric_Corona_and_Engineered_VHH_Blueprint.png", bbox_inches="tight")
    plt.close(fig)


def make_graphical_abstract():
    fig, ax = plt.subplots(figsize=(5.5, 2.5), dpi=300)
    ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.4)
    ax.text(5.0, 5.0, "960-Pt Interior Z-Rung Cryo-EM Audit (9 Patient Aβ Fibrils): Limits of Epitope Gating",
            fontsize=7.8, fontweight="bold", ha="center", color="#0F172A")

    p1 = mpatches.FancyBboxPatch((0.2, 1.45), 4.5, 3.05, boxstyle="round,pad=0.16", fc="#FEF2F2", ec=C_CAA, lw=1.4)
    ax.add_patch(p1)
    ax.text(2.45, 4.10, "No Universal Static Epitope Gate", fontsize=7.5, fontweight="bold", ha="center", color=C_CAA)
    ax.text(2.45, 3.30, "V40 Buried | A42 Partial", fontsize=8.0, fontweight="bold", ha="center", color="#991B1B")
    ax.text(2.45, 2.55, "E3–D7 on Plaque 8EZE | All 7 mAbs Hit CAA", fontsize=6.5, ha="center", color="#1E293B")
    ax.text(2.45, 1.85, "Fibril ends & 1-ch 8QN7 cause artifacts", fontsize=6.6, fontweight="bold", ha="center", color="#475569")

    p2 = mpatches.FancyBboxPatch((5.3, 1.45), 4.5, 3.05, boxstyle="round,pad=0.16", fc="#F0FDFA", ec=C_VHH, lw=1.4)
    ax.add_patch(p2)
    ax.text(7.55, 4.10, "Format & Geometry Engineering", fontsize=7.5, fontweight="bold", ha="center", color=C_VHH)
    ax.text(7.55, 3.30, "Apex-Sparing VHH-TREM2", fontsize=8.0, fontweight="bold", ha="center", color="#115E59")
    ax.text(7.55, 2.55, "Target growing fibril ends / protofibrils", fontsize=6.7, ha="center", color="#1E293B")
    ax.text(7.55, 1.85, "Preserve Perera (2026) ApoE apex", fontsize=6.8, fontweight="bold", ha="center", color=C_PLAQUE)

    p3 = mpatches.FancyBboxPatch((0.2, 0.16), 9.6, 1.02, boxstyle="round,pad=0.12", fc="#F8FAFC", ec="#64748B", lw=1.0)
    ax.add_patch(p3)
    ax.text(5.0, 0.67, "Selectivity cannot rely on static interior fibril epitopes alone\n→ Engineer via fibril-end/protofibril geometry, compact VHH format & BBB delivery",
            fontsize=6.3, fontweight="bold", ha="center", va="center", color="#334155")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(FIG / "Graphical_Abstract_JMGM.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1(); make_fig2(); make_fig3(); make_fig4(); make_fig5(); make_graphical_abstract()
    print("Generated all 5 Path B JMGM figures + Graphical Abstract cleanly!")
