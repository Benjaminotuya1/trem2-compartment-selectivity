# Multi-Probe Cryo-EM Epitope Auditing of the C-Terminal V40–I41–A42 Triad for Compartment-Selective TREM2 Engagement

**Author:** Benjamin Goodluck Otuya  
**Affiliation:** Department of Human Physiology, Ahmadu Bello University, Zaria, Nigeria  
**Target Journal:** *ACS Chemical Neuroscience*

## Overview
This repository archives all deterministic Python analysis scripts, processed CSV/JSON outputs, exploratory OpenMM 8 OBC2 simulation scripts, and publication-grade 300-DPI figures for our structural audit of nine patient-derived cryo-EM amyloid-β (Aβ) fibril polymorphs (four parenchymal plaque Aβ42: `7Q4B`, `7Q4M`, `8EZD`, `8EZE`; five vascular CAA Aβ40: `8QN6`, `8QN7`, `8FF2`, `8FF3`, `8BG0`) integrated with Kober et al. (2016) experimental TREM2 mutagenesis data (`PDB: 5UD7`) and steric ApoE/phospholipid corona occlusion modeling.

## Key Findings
1. **Nine-Fibril Multi-Probe SASA Audit (`1.4, 3.0, 5.0, 8.0 Å`):** Across all 42 Aβ positions, only the C-terminal **`V40–I41–A42` triad** remains macromolecularly exposed on plaques while staying absent or buried (`0.0 Å²` at `≥5.0 Å`) across all 5 CAA Aβ40 polymorphs. `ALA42` alone covers 3/4 plaque polymorphs (buried in Type II `7Q4M` at `≥5.0 Å`), whereas extending the gate to `VAL40` rescues **4/4 (100%)** plaque coverage.
2. **Kober et al. (2016) Mutagenesis Mapping (`PDB: 5UD7`):** Nasu–Hakola core residues (`Y38`, `T66`) are buried (`0.0 Å²` at `5.0 Å`); `R47` is recessed below the `5.0 Å` macromolecular probe (`0.0 Å²`), while `R62`, `R76`, `R77`, `F74`, `L75`, and `W78` form a shared exposed contact belt engaging both plaque and CAA fibrils.
3. **Exploratory 80-Trajectory OBC2 Pose-Stability Screen:** Non-parametric re-analysis (medians, IQRs, min–max ranges, pose-cluster stratification; zero parametric p-values on correlated seeded placements, zero unphysical enthalpy ratios) confirms polymorph-dependent plaque energetics (`7Q4B` median `−67.94` vs. `7Q4M` `−26.09 kcal/mol`) alongside persistent vascular anchoring (`8QN6` `−21.36`, `8FF2` `−9.76 kcal/mol`).
4. **Steric ApoE Corona Constraint:** A continuous `15–30 Å` ApoE/phospholipid coat sterically occludes *both* direct TREM2 (`~8 Å` reach) and bulky IgG Fab arms (`~10 Å` reach, `~50 Å` footprint), defining compact VHH/nanobody formats (`~16 Å` CDR3 reach, `~25 Å` footprint) targeted to nascent, corona-sparse plaque margins as the physically viable design window.

## Repository Structure
- `run_acscn_comprehensive_audit.py` — Deterministic multi-probe SASA (`1.4–8.0 Å`), Kober 2016 mapping, steric corona occlusion, and exploratory MD pose-cluster audit.
- `Kaggle_TREM2_vs_Abeta_Seated_64rep.py` — 64-trajectory exploratory OpenMM 8 OBC2 screen (`7Q4B` vs. `8QN6`, 4 TREM2 variants).
- `Kaggle_TREM2_Replication_7Q4M_8FF2.py` — 16-trajectory independent polymorph screen (`7Q4M` vs. `8FF2`) with `vdW` / `Elec+GB` decomposition.
- `make_acscn_figures.py` — Reproduces all 4 publication figures and the ACS TOC graphic.
- `results_local/` — Processed multi-probe SASA, Kober mapping, steric corona, and pose-cluster CSV/JSON tables.
- `trem2_seated_results/` & `trem2_rep_results/` — Raw per-replicate exploratory MD enthalpies and top-6 contact tables.
- `figures/` — Publication-ready 300-DPI PNG figures + TOC graphic.

## Reproducibility
```bash
pip install -r requirements.txt
python run_acscn_comprehensive_audit.py
python make_acscn_figures.py
```
