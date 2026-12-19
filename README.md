# Interior-Rung Multi-Probe Cryo-EM Auditing of Aβ Fibril Polymorphs & Format-Driven Design Constraints for TREM2 Bispecifics

**Author:** Benjamin Goodluck Otuya  
**Affiliation:** Department of Human Physiology, Ahmadu Bello University, Zaria, Nigeria  
**Target Journal:** *Journal of Molecular Graphics and Modelling* (*JMGM*, Elsevier)

## Overview
This repository archives all deterministic 960-point Shrake–Rupley multi-probe SASA scripts (strictly on per-protofilament sandwiched interior Z-rungs of RCSB Biological Assembly 1 `_asm1.cif` files), scale-free accessible fraction (`f`) datasets, multi-layer Phase 3 clinical antibody audits, exploratory OpenMM 8 OBC2 MD scripts/tables, and 300-DPI figures supporting our *JMGM* manuscript.

## Key Findings
1. **No Universal Static Interior Epitope Switch:** When audited strictly on sandwiched interior Z-rungs across all nine RCSB Biological Assembly 1 structures (removing fibril-end and single-chain `8QN7` artifacts), `VAL40` is buried at `5.0 Å` (`0.0 Å²`) in 3/4 plaque polymorphs (`7Q4B`, `7Q4M`, `8EZD`) and in CAA `8BG0` (middle-rung chains `A/C`); `ALA42` is occluded in Type II plaque `7Q4M` (`0.0 Å²`); and N-terminal `E3–D7` is more exposed on plaque `8EZE` (`288.9 Å²`) than on CAA `8QN6` (`150.1 Å²`) or `8FF2` (`181.7 Å²`).
2. **Modeling Pitfall Quantified:** Evaluating single-layer asymmetric units (`8BG0`) or single-chain depositions (`8QN7`) inflates surface exposure to `84–678 Å²` due to missing inter-layer occluders, creating false-positive epitope gates.
3. **Clinical Phase 3 Antibody Audit:** All seven Phase 3 clinical anti-Aβ monoclonal antibodies target epitopes exposed on multi-layer CAA interior rungs (`7.7–29.1 Å²/res` at `5.0 Å`).
4. **Format- & Geometry-Driven Design Rules:** Integrating Kober et al. (2016) mutagenesis, Perera et al. (2026) XL-MS ApoE-apex mapping, exploratory 80-trajectory OBC2 pose clusters, and steric corona modeling (`0–35 Å`) redirects compartment-selective TREM2 engineering toward growing fibril-end/protofibril targeting, compact VHH formats, parenchymal BBB-shuttled delivery, and ApoE-apex-sparing TREM2 engagement.

## Reproducibility
```bash
pip install -r requirements.txt
python run_jmgm_960pt_audit.py
python make_jmgm_figures.py
```
