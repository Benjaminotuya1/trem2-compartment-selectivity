"""
Generate Figure 5: Clinical Phase 3 Antibody Epitope Pareto Map vs. V40-I41-A42 Triad Gate.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import pearsonr, spearmanr

OUT = Path(__file__).resolve().parent
RES = OUT / "results_local"
FIG = OUT / "figures_acscn"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5,
    "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300,
})

df = pd.read_csv(RES / "clinical_antibody_aria_benchmark.csv")
clin = df.dropna(subset=["Phase3_ARIA_E_pct"]).copy()
prop = df[df["Phase3_ARIA_E_pct"].isna()].iloc[0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Panel A: 2D Clinical Pareto Plane (CAA 8.0 A Exposure vs Plaque 8.0 A Exposure)
# Shade unoccupied high-plaque / zero-CAA quadrant
ax1.axvspan(-5, 18, ymin=0.45, ymax=1.0, color="#F0FDFA", alpha=0.85, zorder=0)
ax1.axvspan(55, 122, ymin=0.0, ymax=1.0, color="#FEF2F2", alpha=0.55, zorder=0)
ax1.text(16.0, 127, "Unoccupied Low-CAA /\nHigh-Plaque Quadrant", color="#0F766E", fontsize=8.0, fontweight="bold", ha="center", va="top")
ax1.text(88, 127, "All 7 Clinical Phase 3 mAbs\n(3–5/5 CAA Folds Exposed)", color="#991B1B", fontsize=8.0, fontweight="bold", ha="center", va="top")

# Plot clinical mAbs sized & colored by ARIA-E
sc = ax1.scatter(
    clin["CAA_8A_PerRes"], clin["Plaque_8A_PerRes"],
    s=95 + clin["Phase3_ARIA_E_pct"] * 7.5,
    c=clin["Phase3_ARIA_E_pct"], cmap="YlOrRd", vmin=0, vmax=38,
    edgecolor="#1E293B", linewidth=1.0, zorder=4
)
# Plot proposed V40-I41-A42 gate
ax1.scatter([prop["CAA_8A_PerRes"]], [prop["Plaque_8A_PerRes"]], s=260, marker="*",
            color="#0F766E", edgecolor="#0F172A", linewidth=1.0, zorder=5, label="Proposed V40–I41–A42 Gate (4/4 plaque, 0/5 CAA)")

# Clean non-overlapping label offsets
offsets = {
    "Aducanumab":   (-2, -13),
    "Donanemab":    (2, 9),
    "Bapineuzumab": (-10, 9),
    "Lecanemab":    (-22, 6),
    "Gantenerumab": (3, -12),
    "Solanezumab":  (-22, 7),
    "Crenezumab":   (-26, -6),
}
for _, r in clin.iterrows():
    dx, dy = offsets[r["Antibody"]]
    ax1.annotate(f"{r['Antibody']}\n({r['Phase3_ARIA_E_pct']:.1f}% ARIA-E)",
                 xy=(r["CAA_8A_PerRes"], r["Plaque_8A_PerRes"]),
                 xytext=(r["CAA_8A_PerRes"] + dx, r["Plaque_8A_PerRes"] + dy),
                 fontsize=7.6, fontweight="bold", color="#1E293B",
                 arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7))

ax1.annotate("V40–I41–A42 Triad Gate\n(100.7 Å²/res plaque; 0.0 Å² CAA)",
             xy=(0.0, 100.7), xytext=(12, 90),
             fontsize=8.0, fontweight="bold", color="#0F766E",
             arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.2))

cbar = fig.colorbar(sc, ax=ax1, fraction=0.036, pad=0.02)
cbar.set_label("Published Phase 3 ARIA-E (%)", fontsize=8.5)
ax1.set_xlim(-6, 122)
ax1.set_ylim(0, 132)
ax1.set_xlabel("Mean CAA Aβ40 Epitope Exposure at 8.0 Å Fab Probe (Å²/residue)")
ax1.set_ylabel("Mean Plaque Aβ42 Epitope Exposure at 8.0 Å Fab Probe (Å²/residue)")
ax1.set_title("A. Clinical Phase 3 Epitope Pareto Map Across 9 Patient Fibrils")

# Panel B: Plaque-minus-CAA Selectivity Index vs Phase 3 ARIA-E (%)
x = clin["Selectivity_Index_P_minus_V_8A"].values
y = clin["Phase3_ARIA_E_pct"].values
r_val, p_r = pearsonr(x, y)
rho_val, p_rho = spearmanr(x, y)

cols = ["#DC2626" if v >= 10 else "#2563EB" for v in y]
ax2.scatter(x, y, s=95, c=cols, edgecolor="#1E293B", lw=1.0, zorder=4)
# Linear trend line (exploratory)
m, b = np.polyfit(x, y, 1)
xs_line = np.linspace(-90, 45, 100)
ax2.plot(xs_line, m * xs_line + b, color="#475569", ls="--", lw=1.5, zorder=2)
ax2.axvline(0, color="#0F172A", lw=1.0, ls=":")
# Show V40-I41-A42 selectivity index marker on x-axis
ax2.axvline(prop["Selectivity_Index_P_minus_V_8A"], color="#0F766E", lw=2.0, ls="-.")
ax2.text(prop["Selectivity_Index_P_minus_V_8A"] - 3, 15, "V40–I41–A42\nGate\n(+100.7 Å²/res)",
         color="#0F766E", fontsize=8.0, fontweight="bold", ha="right", va="center")

lbl_off2 = {
    "Aducanumab":   (6, -0.5),
    "Donanemab":    (6, -1.5),
    "Bapineuzumab": (5, 1.2),
    "Lecanemab":    (5, -2.0),
    "Gantenerumab": (5, 1.0),
    "Solanezumab":  (-42, 0.5),
    "Crenezumab":   (-10, 3.8),
}
for _, r in clin.iterrows():
    dx, dy = lbl_off2[r["Antibody"]]
    ax2.annotate(r["Antibody"], xy=(r["Selectivity_Index_P_minus_V_8A"], r["Phase3_ARIA_E_pct"]),
                 xytext=(r["Selectivity_Index_P_minus_V_8A"] + dx, r["Phase3_ARIA_E_pct"] + dy),
                 fontsize=7.8, fontweight="bold", color="#1E293B")

ax2.text(0.45, 0.96, f"Exploratory clinical trend (n = 7 mAbs):\nPearson r = {r_val:.2f} (p = {p_r:.3f})\nSpearman ρ = {rho_val:.2f} (p = {p_rho:.3f})",
         transform=ax2.transAxes, fontsize=7.9, va="top",
         bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1"))

ax2.set_xlim(-95, 112)
ax2.set_ylim(-3, 41)
ax2.set_xlabel("Plaque − CAA 8.0 Å Selectivity Index (Å²/residue)")
ax2.set_ylabel("Published Phase 3 ARIA-E Incidence (%)")
ax2.set_title("B. Negative Plaque−CAA Selectivity Tracks Phase 3 ARIA-E")

fig.tight_layout(pad=1.5)
fig.savefig(FIG / "Figure_5_Clinical_Phase3_Antibody_Pareto.png", bbox_inches="tight")
plt.close(fig)
print("Generated Figure 5 cleanly!")
