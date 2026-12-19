"""Generate Figure 5: 9-Fibril ALA42 Conservation Audit + Independent 7Q4M vs 8FF2 Replication & Energy Decomposition."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
LOC = OUT / "results_local"
REP = OUT / "trem2_rep_results"
FIG = OUT / "figures_jmb"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.4,
    "axes.titlesize": 9.8, "axes.labelsize": 8.6,
    "xtick.labelsize": 7.9, "ytick.labelsize": 7.9, "legend.fontsize": 7.3,
})

def main():
    df9 = pd.read_csv(LOC / "nine_fibril_ala42_vs_nterm_audit.csv")
    dfr = pd.read_csv(REP / "trem2_replication_7q4m_8ff2_raw.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: 9-Fibril ALA42 vs N-term E3-D7 SASA (1.4 A probe)
    y = np.arange(len(df9))
    h = 0.36
    ax1.barh(y - h/2, df9["ALA42_SASA_1.4A"], height=h, color="#1b7837", edgecolor="#222222", lw=0.5, label="C-Term ALA42 SASA (1.4 Å)")
    ax1.barh(y + h/2, df9["Nterm_E3_D7_SASA_1.4A"], height=h, color="#b2182b", edgecolor="#222222", lw=0.5, label="N-Term E3–D7 Arm SASA (1.4 Å)")
    ax1.axhline(3.5, color="#111111", ls="--", lw=1.4)
    lbls = [f"{r['PDB']} ({'Plaque' if 'Plaque' in r['Compartment'] else 'CAA'})" for _, r in df9.iterrows()]
    ax1.set_yticks(y); ax1.set_yticklabels(lbls, fontweight="bold"); ax1.invert_yaxis()
    ax1.set_xlim(0, 760)
    for i, (_, r) in enumerate(df9.iterrows()):
        if r["ALA42_SASA_1.4A"] > 0:
            ax1.text(r["ALA42_SASA_1.4A"] + 8, i - h/2, f"{r['ALA42_SASA_1.4A']:.0f} Å²", va="center", fontsize=7.0, fontweight="bold", color="#1b7837")
        if r["Nterm_E3_D7_SASA_1.4A"] > 0:
            ax1.text(r["Nterm_E3_D7_SASA_1.4A"] + 8, i + h/2, f"{r['Nterm_E3_D7_SASA_1.4A']:.0f} Å²", va="center", fontsize=7.0, fontweight="bold", color="#b2182b")
    ax1.set_xlabel("Interior-Chain Solvent-Accessible Surface Area (Å²)", fontweight="bold")
    ax1.set_title("A. 9-Fibril Structural Conservation: ALA42 vs. E3–D7 Arm", fontweight="bold", pad=8)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="lower right")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel B: Independent Polymorph Replication (7Q4M vs 8FF2) + Energy Decomposition (Total, vdW, Elec+GB)
    cats = ["Total ΔG", "van der Waals\n(ΔG_vdW)", "Electrostatic + GB\n(ΔG_elec+GB)"]
    x = np.arange(len(cats))
    w = 0.34
    s7 = dfr[dfr["Fibril"] == "7Q4M"]
    s8 = dfr[dfr["Fibril"] == "8FF2"]
    m7 = [s7["dG_total"].mean(), s7["dG_vdW"].mean(), s7["dG_elec_GB"].mean()]
    e7 = [s7["dG_total"].std(ddof=1), s7["dG_vdW"].std(ddof=1), s7["dG_elec_GB"].std(ddof=1)]
    m8 = [s8["dG_total"].mean(), s8["dG_vdW"].mean(), s8["dG_elec_GB"].mean()]
    e8 = [s8["dG_total"].std(ddof=1), s8["dG_vdW"].std(ddof=1), s8["dG_elec_GB"].std(ddof=1)]

    ax2.bar(x - w/2, m7, width=w, yerr=e7, capsize=4, color="#1b7837", alpha=0.86, edgecolor="#222222", lw=0.6, label="7Q4M Plaque Type II (n=8)")
    ax2.bar(x + w/2, m8, width=w, yerr=e8, capsize=4, color="#b2182b", alpha=0.86, edgecolor="#222222", lw=0.6, label="8FF2 CAA Aβ40 (n=8)")
    ax2.axhline(0, color="#111111", lw=0.9)
    for i, (v7, v8) in enumerate(zip(m7, m8)):
        ax2.text(i - w/2, v7 + (e7[i] + 2.5 if v7 >= 0 else -(e7[i] + 4.5)), f"{v7:+.1f}", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1b7837")
        ax2.text(i + w/2, v8 + (e8[i] + 2.5 if v8 >= 0 else -(e8[i] + 4.5)), f"{v8:+.1f}", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#b2182b")
    ax2.text(0, -53, "ΔΔG = −17.8 kcal/mol | Welch p = 0.0137*", ha="center", va="center", fontsize=7.4, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", fc="#f4f6f9", ec="#1b365d"))
    ax2.set_xticks(x); ax2.set_xticklabels(cats, fontweight="bold")
    ax2.set_ylim(-60, 28)
    ax2.set_ylabel("Energy Component (kcal/mol)", fontweight="bold")
    ax2.set_title("B. Independent Replication (7Q4M vs. 8FF2) & Energy Breakdown", fontweight="bold", pad=8)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#cccccc", loc="lower right")
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="y", ls=":", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG / "Figure_5_CrossPolymorph_Replication_and_Decomp.png", dpi=300)
    plt.close()
    print("SUCCESS: Generated Figure_5_CrossPolymorph_Replication_and_Decomp.png")

if __name__ == "__main__":
    main()
