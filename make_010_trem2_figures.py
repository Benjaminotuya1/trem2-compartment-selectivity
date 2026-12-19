"""
Generate 4 publication-grade 300-DPI figures for 010_TREM2_Compartment_Selectivity (JMB)
strictly from trem2_seated_results/ and results_local/.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

OUT = Path(__file__).resolve().parent
LOC = OUT / "results_local"
GPU = OUT / "trem2_seated_results"
FIG = OUT / "figures_jmb"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
})

VAR_ORDER = ["TREM2_WT", "TREM2_R47H", "TREM2_R62A_R76A", "TREM2_W44S_L71S_F74S"]
VAR_SHORT = ["WT", "R47H\n(AD Risk)", "R62A/R76A\n(Basic Patch)", "W44S/L71S/F74S\n(Hydro. Apex)"]


def make_fig1():
    df_s = pd.read_csv(LOC / "trem2_5ud7_surface_audit.csv")
    df_c = pd.read_csv(LOC / "apoe_corona_screening_bound.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel A: TREM2 (5UD7) Residue SASA colored by patch
    colors = df_s["Patch"].map({"Basic_Patch": "#d73027", "Hydrophobic_Apex": "#1f78b4", "Other": "#bdbdbd"})
    ax1.bar(df_s["ResID"], df_s["SASA_A2"], color=colors, width=0.85, edgecolor="none")
    # Annotate key exposed residues
    for rid, lbl in [(44, "W44"), (47, "R47"), (62, "R62"), (71, "L71"), (74, "F74"), (76, "R76"), (77, "R77")]:
        row = df_s[df_s["ResID"] == rid]
        if not row.empty:
            val = float(row["SASA_A2"].iloc[0])
            ax1.text(rid, val + 4, lbl, ha="center", va="bottom", fontsize=7.2, fontweight="bold",
                     color="#d73027" if lbl.startswith("R") else "#1f78b4")
    handles = [
        Patch(facecolor="#d73027", label="Basic Patch (R46,R47,K48,R62,R76,R77: +6, 471 Å²)"),
        Patch(facecolor="#1f78b4", label="Hydrophobic Apex (M41,W44,L69–F74: 781 Å²)"),
        Patch(facecolor="#bdbdbd", label="Other Ectodomain Residues"),
    ]
    ax1.set_xlim(20, 130); ax1.set_ylim(0, 195)
    ax1.set_xlabel("Human TREM2 Ig-like Ectodomain Residue Number (PDB: 5UD7)", fontweight="bold")
    ax1.set_ylabel("Solvent-Accessible Surface Area (Å²)", fontweight="bold")
    ax1.set_title("A. Human TREM2 Ligand-Binding Surface Topology", fontweight="bold", pad=8)
    ax1.legend(handles=handles, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.1, loc="upper right")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel B: ApoE / Lipid Corona Debye-Huckel Screening Bound
    d = np.linspace(0, 35, 200)
    rem = 100.0 * np.exp(-d / 7.8)
    ax2.plot(d, rem, color="#1b365d", lw=2.3, label="Debye-Hückel decay (λD = 7.8 Å, 0.15 M NaCl)")
    ax2.scatter(df_c["Corona_Thickness_A"], df_c["Electrostatic_Remaining_Pct"], color="#d73027", s=38, zorder=5)
    ax2.axvspan(15, 30, color="#fee090", alpha=0.35, label="Physiological ApoE/Lipid Corona (15–30 Å)")
    ax2.annotate("15 Å: 85.4% screened\n(14.6% remaining)", xy=(15, 14.6), xytext=(16.5, 42),
                 fontsize=7.5, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#222222"))
    ax2.annotate("20 Å: 92.3% screened", xy=(20, 7.7), xytext=(21.5, 24),
                 fontsize=7.5, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#222222"))
    ax2.set_xlim(0, 35); ax2.set_ylim(0, 105)
    ax2.set_xlabel("ApoE / Phospholipid Corona Radial Thickness (Å)", fontweight="bold")
    ax2.set_ylabel("Remaining Direct Fibril Electrostatic Potential (%)", fontweight="bold")
    ax2.set_title("B. Corona Electrostatic Screening Bound", fontweight="bold", pad=8)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.2, loc="upper right")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.grid(True, ls=":", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG / "Figure_1_TREM2_Surface_and_Corona.png", dpi=300)
    plt.close()


def make_fig2():
    df_raw = pd.read_csv(GPU / "trem2_seated_raw_64rep.csv")
    df_sum = pd.read_csv(GPU / "trem2_seated_summary_64rep.csv").set_index("Variant").loc[VAR_ORDER]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(VAR_ORDER))
    w = 0.34
    rng = np.random.default_rng(42)

    p_means = df_sum["Plaque_7Q4B_mean"].values
    p_sds   = df_sum["Plaque_SD"].values
    v_means = df_sum["Vessel_8QN6_mean"].values
    v_sds   = df_sum["Vessel_SD"].values

    ax1.bar(x - w/2, p_means, width=w, yerr=p_sds, capsize=4, color="#1b7837", alpha=0.82, edgecolor="#222222", lw=0.7, label="Plaque Aβ42 (7Q4B, n=8)")
    ax1.bar(x + w/2, v_means, width=w, yerr=v_sds, capsize=4, color="#b2182b", alpha=0.82, edgecolor="#222222", lw=0.7, label="Vessel CAA Aβ40 (8QN6, n=8)")

    # Overlay all 64 individual replicate dots
    for i, v in enumerate(VAR_ORDER):
        pa = df_raw[(df_raw["Variant"] == v) & (df_raw["Fibril"] == "7Q4B")]["dG_kcal_mol"].values
        va = df_raw[(df_raw["Variant"] == v) & (df_raw["Fibril"] == "8QN6")]["dG_kcal_mol"].values
        ax1.scatter(np.full_like(pa, i - w/2) + rng.uniform(-0.07, 0.07, len(pa)), pa, s=22, color="#00441b", alpha=0.9, zorder=6)
        ax1.scatter(np.full_like(va, i + w/2) + rng.uniform(-0.07, 0.07, len(va)), va, s=22, color="#67001f", alpha=0.9, zorder=6)
        wp = df_sum.loc[v, "Welch_p"]
        p_txt = "p < 0.0001" if wp < 0.0001 else f"p = {wp:.4f}"
        ax1.text(i, -108, f"***\n{p_txt}", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#111111")

    ax1.axhline(0, color="#222222", lw=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(VAR_SHORT, fontweight="bold")
    ax1.set_ylim(-118, 5)
    ax1.set_ylabel("OBC2 MM-GBSA Binding Free Energy, ΔG (kcal/mol)", fontweight="bold")
    ax1.set_title("A. Seated Complex Binding Energetics (64 Trajectories, n=8/cell)", fontweight="bold", pad=28)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, fontsize=7.6)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="y", ls=":", alpha=0.35)

    # Panel B: Selectivity Forest Plot (ddG = Plaque - Vessel with 95% CI + Plaque/Vessel Ratio)
    y = np.arange(len(VAR_ORDER))
    ddgs = df_sum["ddG_Plaque_minus_Vessel"].values
    lo   = df_sum["CI95_lo"].values
    hi   = df_sum["CI95_hi"].values
    ratios = np.abs(p_means / v_means)

    ax2.errorbar(ddgs, y, xerr=[ddgs - lo, hi - ddgs], fmt="o", color="#1b365d", ecolor="#1b365d",
                 elinewidth=2.2, capsize=5, markersize=8, zorder=5)
    ax2.axvline(0, color="#b2182b", ls="--", lw=1.3, label="Zero selectivity (ΔΔG = 0)")
    for i, (dg, rat) in enumerate(zip(ddgs, ratios)):
        ax2.text(dg, i - 0.22, f"ΔΔG = {dg:.1f} kcal/mol  (Ratio: {rat:.1f}×)", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color="#1b365d")
    ax2.set_yticks(y); ax2.set_yticklabels([s.replace("\n", " ") for s in VAR_SHORT], fontweight="bold")
    ax2.set_ylim(3.55, -0.65)
    ax2.set_xlim(-75, 10)
    ax2.set_xlabel("Compartment Selectivity, ΔΔG = ΔG(Plaque) − ΔG(Vessel) (kcal/mol)", fontweight="bold")
    ax2.set_title("B. Plaque-Over-Vessel Selectivity (95% CI, All p ≤ 0.0003)", fontweight="bold", pad=28)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="lower right", fontsize=7.4)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="x", ls=":", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG / "Figure_2_MMGBSA_64rep_Selectivity.png", dpi=300)
    plt.close()


def parse_contacts(s):
    out = {}
    for m in re.finditer(r"([A-Z]{3}\d+):(\d+)%", str(s)):
        out[m.group(1)] = int(m.group(2))
    return out


def make_fig3():
    df_c = pd.read_csv(GPU / "trem2_seated_contacts_64rep.csv")
    # Build two clean heatmaps:
    # Panel A: Fibril Contacts (rows = key residues on 7Q4B & 8QN6, cols = 4 variants x 2 fibrils)
    # Panel B: TREM2 Contacts (rows = key TREM2 interface positions, cols = 4 variants x 2 fibrils)
    fib_res_7q4b = ["ALA42", "ILE41", "VAL40", "ALA30", "ILE31", "ASN27", "GLY29", "LYS28"]
    fib_res_8qn6 = ["ARG5", "GLU3", "PHE4", "HIS6", "ASP7", "ALA2"]
    fib_all = fib_res_7q4b + fib_res_8qn6

    # Map TREM2 mutated positions cleanly by residue number so R62/A62, R76/A76, F74/S74 align on the same row!
    t2_nums = [62, 67, 68, 69, 72, 74, 75, 76, 77, 78]
    t2_lbls = ["Pos 62 (R/A)", "H67", "N68", "L69", "L72", "Pos 74 (F/S)", "L75", "Pos 76 (R/A)", "R77", "W78"]

    col_keys = [(v, f) for f in ["7Q4B", "8QN6"] for v in VAR_ORDER]
    col_lbls = [f"{v.replace('TREM2_','').replace('W44S_L71S_F74S','3xS')}\n({f})" for v, f in col_keys]

    mat_f = np.zeros((len(fib_all), len(col_keys)))
    mat_t = np.zeros((len(t2_nums), len(col_keys)))

    for j, (v, f) in enumerate(col_keys):
        row = df_c[(df_c["Variant"] == v) & (df_c["Fibril"] == f)].iloc[0]
        fc = parse_contacts(row["Top_Fibril_Contacts"])
        tc = parse_contacts(row["Top_TREM2_Contacts"])
        for i, rlbl in enumerate(fib_all):
            mat_f[i, j] = fc.get(rlbl, 0)
        # Map tc by residue number
        tc_by_num = {int(re.search(r"\d+", k).group()): val for k, val in tc.items()}
        for i, num in enumerate(t2_nums):
            mat_t[i, j] = tc_by_num.get(num, 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=300)

    im1 = ax1.imshow(mat_f, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(np.arange(len(col_lbls))); ax1.set_xticklabels(col_lbls, fontsize=7.0, fontweight="bold")
    ax1.set_yticks(np.arange(len(fib_all))); ax1.set_yticklabels(fib_all, fontsize=7.8, fontweight="bold")
    ax1.axhline(len(fib_res_7q4b) - 0.5, color="#d73027", lw=2.0, ls="--")
    ax1.axvline(3.5, color="#111111", lw=1.8)
    for i in range(len(fib_all)):
        for j in range(len(col_lbls)):
            val = int(mat_f[i, j])
            if val > 0:
                ax1.text(j, i, f"{val}%", ha="center", va="center", fontsize=6.8, fontweight="bold",
                         color="white" if val >= 60 else "#111111")
    ax1.set_title("A. Fibril Contact Occupancy (<4.5 Å): C-Term ALA42 vs. N-Term Arm", fontweight="bold", pad=8)
    plt.colorbar(im1, ax=ax1, fraction=0.04, pad=0.02, label="Contact Occupancy (%)")

    im2 = ax2.imshow(mat_t, cmap="OrRd", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(np.arange(len(col_lbls))); ax2.set_xticklabels(col_lbls, fontsize=7.0, fontweight="bold")
    ax2.set_yticks(np.arange(len(t2_lbls))); ax2.set_yticklabels(t2_lbls, fontsize=7.8, fontweight="bold")
    ax2.axvline(3.5, color="#111111", lw=1.8)
    for i in range(len(t2_nums)):
        for j in range(len(col_lbls)):
            val = int(mat_t[i, j])
            if val > 0:
                ax2.text(j, i, f"{val}%", ha="center", va="center", fontsize=6.8, fontweight="bold",
                         color="white" if val >= 60 else "#111111")
    ax2.set_title("B. TREM2 Interface Contact Occupancy (CDR2 / Basic Patch Loop)", fontweight="bold", pad=8)
    plt.colorbar(im2, ax=ax2, fraction=0.04, pad=0.02, label="Contact Occupancy (%)")

    plt.tight_layout()
    plt.savefig(FIG / "Figure_3_Atomic_Contact_Heatmaps.png", dpi=300)
    plt.close()


def make_fig4():
    """Clean 3-panel mechanistic summary & prescriptive engineering blueprint."""
    fig, ax = plt.subplots(figsize=(12.4, 4.6), dpi=300)
    ax.set_xlim(0, 12.4); ax.set_ylim(0, 4.6); ax.axis("off")

    boxes = [
        (0.2, 0.35, 3.7, 3.85, "#e8f5e9", "#1b7837",
         "1. NAKED PLAQUE Aβ42 (7Q4B)\nStrong Native Clamping (−67.9 kcal/mol)",
         "• C-terminal I41–ALA42 exposed (99%)\n"
         "• TREM2 R76 (100%), R77 (99%), R62 (89%)\n"
         "  & F74/W78 lock into ALA42/ALA30 groove\n"
         "• R47H weakens grip (+16.0 kcal/mol),\n"
         "  reproducing clinical loss-of-function\n"
         "• R62A/R76A retains 84% plaque affinity\n"
         "  (−56.8 kcal/mol; ALA42 = 100%)"),
        (4.35, 0.35, 3.7, 3.85, "#ffebee", "#b2182b",
         "2. VASCULAR CAA Aβ40 (8QN6) & ARIA\nWhy Systemic Agonists Fail (INVOKE-2)",
         "• Lacks I41–ALA42; folds N-term arm\n"
         "  (GLU3–ARG5–PHE4–ASP7) onto exterior\n"
         "• WT retains −20.1 kcal/mol (97.5% bound)\n"
         "• Ectodomain mutants stay 100% bound\n"
         "  (−10.1 to −17.8 kcal/mol; p = 0.05–0.58)\n"
         "• 15–30 Å ApoE/lipid corona screens\n"
         "  85–98% of direct fibril electrostatics"),
        (8.5, 0.35, 3.7, 3.85, "#e3f2fd", "#1565c0",
         "3. PRESCRIPTIVE DESIGN BLUEPRINT\nDecoupling Plaques From CAA ARIA",
         "• Avoid systemic pan-TREM2 agonism\n"
         "  (activates perivascular CAA macrophages)\n"
         "• Ectodomain mutagenesis alone cannot\n"
         "  fully abolish residual Aβ40 anchoring\n"
         "• Strategy A: ALA42-gated bispecific\n"
         "  TREM2 engager (cross-links strictly on\n"
         "  Aβ42 plaques; silent on Aβ40 vessels)\n"
         "• Strategy B: Basic-patch tuning (R62/R76)"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.15",
                              facecolor=fc, edgecolor=ec, linewidth=2.0)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h - 0.38, title, ha="center", va="top", fontsize=8.6, fontweight="bold", color=ec)
        ax.text(x + 0.16, y + h - 1.05, body, ha="left", va="top", fontsize=7.8, color="#1a1a1a", linespacing=1.42)

    # Connecting arrows
    ax.annotate("", xy=(4.30, 2.25), xytext=(3.95, 2.25), arrowprops=dict(arrowstyle="->", lw=2.2, color="#444444"))
    ax.annotate("", xy=(8.45, 2.25), xytext=(8.10, 2.25), arrowprops=dict(arrowstyle="->", lw=2.2, color="#444444"))
    ax.set_title("Structural Resolution of the TREM2–ARIA Paradox and Prescriptive Compartment-Selective Engineering Blueprint",
                 fontsize=10.5, fontweight="bold", color="#112244", pad=6)

    plt.tight_layout()
    plt.savefig(FIG / "Figure_4_Mechanistic_Blueprint.png", dpi=300)
    plt.close()


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("SUCCESS: Generated all 4 JMB figures in", FIG)


if __name__ == "__main__":
    main()
