# Multi-Probe Cryo-EM Surface Auditing & Steric Corona Modeling of the C-Terminal V40–I41–A42 Region for Engineered TREM2 Bispecifics

**Author:** Benjamin Goodluck Otuya  
**Affiliation:** Department of Human Physiology, Ahmadu Bello University, Zaria, Nigeria  
**Target Journal:** *Journal of Molecular Graphics and Modelling* (*JMGM*, Elsevier)

## Overview
This repository contains all deterministic 960-point Shrake–Rupley multi-probe SASA scripts, scale-free accessible fraction (`f`) datasets, multi-layer Phase 3 clinical antibody quadrant benchmarks, exploratory OpenMM 8 OBC2 MD scripts/tables, and 300-DPI figures supporting our *JMGM* manuscript.

## Key Methodological & Scientific Highlights
1. **960-Point Multi-Probe SASA & Scale-Free Accessible Fraction (`f`):** Audited nine patient-derived cryo-EM Aβ fibrils (`1.4, 3.0, 5.0, 8.0 Å` probes) with strict separation of `RESOLVED`, `UNRESOLVED_CRYOEM` (`NaN`), and `SEQ_ABSENT` (`I41–A42` in Aβ40). `VAL40` is exposed across **4/4 plaque Aβ42 polymorphs** (`48.0–61.0 Å²` at `1.4 Å`; `33.0–52.4 Å²`, `f = 0.0085–0.0134` at `5.0 Å`), rescuing Type II plaque `7Q4M` where `ALA42` drops to `0.3 Å²` (`f = 0.0001`). Interior protofilaments of all 5 CAA Aβ40 structures terminate at residues `37–39`.
2. **Multi-Layer Clinical Phase 3 Antibody Quadrant Map (`8QN7` Excluded):** Single-chain `8QN7` (`1` chain) is excluded from multi-layer exposure averages. All seven Phase 3 clinical anti-Aβ mAbs (`aducanumab`, `gantenerumab`, `donanemab`, `bapineuzumab`, `lecanemab`, `solanezumab`, `crenezumab`) target epitopes exposed on multi-layer CAA Aβ40 stacks (`46.0–121.4 Å²/res`, `f = 0.0045–0.0115`), leaving the high-plaque/low-CAA quadrant unoccupied.
3. **Kober (2016) + Perera (2026) TREM2 Surface Architecture:** Separates the ApoE3-binding hydrophobic apex (`M41/W44/L69/L71/F74`, Perera et al. 2026 XL-MS) from the amyloid-facing basic/rim belt (`R62/R76/R77/L75/W78`).
4. **Exploratory 80-Trajectory OBC2 Pose Clusters & Steric Corona Modeling:** Non-parametric pose-cluster summary (medians, IQRs, min–max ranges; zero p-values or unphysical enthalpy ratios) plus steric ApoE corona modeling (`0–35 Å`) showing that an engineered `V40–I41–A42`-gated compact VHH bispecific imposes artificial plaque selectivity at nascent margins while leaving TREM2's ApoE-binding apex intact.

## Reproducibility
```bash
pip install -r requirements.txt
python run_jmgm_960pt_audit.py
python make_jmgm_figures.py
```
