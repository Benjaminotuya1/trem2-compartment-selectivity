"""
UPGRADE A (Local, ~10s) — Cross-Polymorph Structural Conservation Audit Across 9 Patient Cryo-EM Fibrils:
Quantifies interior-chain solvent-accessible surface area (1.4 A & 5.0 A probes) of:
  1. C-terminal Plaque Clamping Motif (I41-ALA42)
  2. Vascular N-Terminal Anchoring Arm (E3-F4-R5-H6-D7)
across 4 Parenchymal Plaque Abeta42 fibrils (7Q4B, 7Q4M, 8EZD, 8EZE) and
5 Vascular CAA Abeta40 fibrils (8QN6, 8QN7, 8FF2, 8FF3, 8BG0).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from Bio.PDB import MMCIFParser

OUT = Path(__file__).resolve().parent
CUR = OUT.parent / "002_structure_curation"
RES = OUT / "results_local"
RES.mkdir(exist_ok=True)

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
STD_AA = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
          "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"}

COHORT = [
    ("7Q4B", "Plaque_Abeta42", "Type I (Sporadic AD)"),
    ("7Q4M", "Plaque_Abeta42", "Type II (FAD/AD)"),
    ("8EZD", "Plaque_Abeta42", "Parenchymal Abeta42"),
    ("8EZE", "Plaque_Abeta42", "Parenchymal Abeta42"),
    ("8QN6", "Vessel_CAA_Abeta40", "CAA Type 2"),
    ("8QN7", "Vessel_CAA_Abeta40", "CAA Type 3"),
    ("8FF2", "Vessel_CAA_Abeta40", "Meningocortical CAA"),
    ("8FF3", "Vessel_CAA_Abeta40", "Meningocortical CAA"),
    ("8BG0", "Vessel_CAA_Abeta40", "Vascular Abeta40"),
]


def fib_sphere(n=64):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.sin(phi)*np.cos(theta), np.sin(phi)*np.sin(theta), np.cos(phi)], axis=1)


def find_cif(pid):
    for p in CUR.rglob(f"{pid}_asm1.cif"):
        return p
    for p in CUR.rglob(f"{pid}.cif"):
        return p
    return None


def audit_fibril(pid, comp, desc):
    cif = find_cif(pid)
    if cif is None:
        return None
    parser = MMCIFParser(QUIET=True)
    model = next(parser.get_structure(pid, str(cif)).get_models())
    # Deduplicate chains
    kept, coms = [], []
    for ch in model.get_chains():
        res_list = [r for r in ch.get_residues() if r.get_resname().strip() in STD_AA]
        if len(res_list) < 20:
            continue
        pts = np.array([a.get_coord() for r in res_list for a in r.get_atoms() if a.element != "H"])
        if len(pts) == 0:
            continue
        c = pts.mean(axis=0)
        if any(np.linalg.norm(c - kc) < 2.5 for kc in coms):
            continue
        kept.append((ch.id, res_list))
        coms.append(c)

    if not kept:
        return None
    # Sort along fibril axis and select interior chains (middle 2 chains if >=4, else all)
    coms_arr = np.array(coms)
    axis = int(np.argmax(coms_arr.var(axis=0)))
    order = np.argsort(coms_arr[:, axis])
    ordered = [kept[i] for i in order]
    n_ch = len(ordered)
    int_idx = set(range(max(0, n_ch//2 - 1), min(n_ch, n_ch//2 + 1))) if n_ch >= 4 else set(range(n_ch))

    # Build full slab heavy atoms
    xyz, rad, is_int, rids, ch_ids = [], [], [], [], []
    all_rids = set()
    for ci, (cid, rlist) in enumerate(ordered):
        for r in rlist:
            rid = r.get_id()[1]
            all_rids.add(rid)
            for a in r.get_atoms():
                if a.element == "H":
                    continue
                el = a.element.strip().upper()
                xyz.append(a.get_coord())
                rad.append(VDW.get(el, 1.70))
                is_int.append(ci in int_idx)
                rids.append(rid)
                ch_ids.append(ci)
    xyz = np.array(xyz); rad = np.array(rad); is_int = np.array(is_int); rids = np.array(rids); ch_ids = np.array(ch_ids)

    pts = fib_sphere(64)
    res_sasa = {}
    for probe in (1.4, 5.0):
        radii = rad + probe
        tree = cKDTree(xyz)
        max_r = float(radii.max())
        int_indices = np.where(is_int)[0]
        s_map = {}
        for i in int_indices:
            c = xyz[i]; r = radii[i]
            nbrs = [j for j in tree.query_ball_point(c, r + max_r) if j != i]
            tp = c + r * pts
            if not nbrs:
                area = 4.0 * np.pi * r * r
            else:
                nc = xyz[nbrs]; nr2 = radii[nbrs] ** 2
                d2 = ((tp[:, None, :] - nc[None, :, :]) ** 2).sum(axis=2)
                area = 4.0 * np.pi * r * r * ((~np.any(d2 < nr2[None, :], axis=1)).sum() / 64.0)
            key = (int(ch_ids[i]), int(rids[i]))
            s_map[key] = s_map.get(key, 0.0) + area
        # Average per residue across interior chains
        df_tmp = pd.DataFrame([{"ch": k[0], "rid": k[1], "sasa": v} for k, v in s_map.items()])
        res_sasa[probe] = df_tmp.groupby("rid")["sasa"].mean().to_dict() if not df_tmp.empty else {}

    ala42_14 = res_sasa[1.4].get(42, 0.0)
    ala42_50 = res_sasa[5.0].get(42, 0.0)
    nterm_14 = sum(res_sasa[1.4].get(r, 0.0) for r in (3, 4, 5, 6, 7))
    nterm_50 = sum(res_sasa[5.0].get(r, 0.0) for r in (3, 4, 5, 6, 7))
    return {
        "PDB": pid, "Compartment": comp, "Polymorph": desc,
        "Resolved_Core": f"{min(all_rids)}-{max(all_rids)}",
        "Has_ALA42": 42 in all_rids,
        "ALA42_SASA_1.4A": round(ala42_14, 1),
        "ALA42_SASA_5.0A": round(ala42_50, 1),
        "Nterm_E3_D7_SASA_1.4A": round(nterm_14, 1),
        "Nterm_E3_D7_SASA_5.0A": round(nterm_50, 1),
    }


def main():
    rows = []
    for pid, comp, desc in COHORT:
        r = audit_fibril(pid, comp, desc)
        if r:
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "nine_fibril_ala42_vs_nterm_audit.csv", index=False)
    print("=== 9-FIBRIL CROSS-POLYMORPH CONSERVATION AUDIT (ALA42 vs. E3-D7 ARM) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
