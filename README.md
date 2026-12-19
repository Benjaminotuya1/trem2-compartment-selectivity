# Structural Basis of TREM2 Discrimination Between Plaque Abeta42 and Vascular CAA Abeta40 Fibrils

Code, 64-trajectory OBC2 MM-GBSA datasets, and figures accompanying:
> **Otuya, B. G.** *Structural Basis of TREM2 Discrimination Between Patient-Derived Plaque Abeta42 and Vascular CAA Abeta40 Fibrils and Physical Limits of Ectodomain Mutagenesis.* (Submitted to *Journal of Molecular Biology*, 2026).

## Reproducibility
1. `python run_local_trem2_structural_audit.py` — Human TREM2 (`5UD7`) SASA/patch audit & Debye-Huckel corona screening.
2. `python Kaggle_TREM2_vs_Abeta_Seated_64rep.py` — 64-trajectory OpenMM GPU OBC2 MD/MM-GBSA & atomic contact mapping (`WT`, `R47H`, `R62A/R76A`, `W44S/L71S/F74S` vs `7Q4B` & `8QN6`).
3. `python make_010_trem2_figures.py` — Generates Figures 1–4 (300 DPI).
