"""
KAGGLE T4 GPU SCRIPT (v2 SEATED INTERFACE) — 010_TREM2_Compartment_Selectivity
64-Trajectory OBC2 Implicit-Solvent MD / MM-GBSA + Atomic Contact Mapping:
  - Orients TREM2's canonical Basic Patch (R46, R47, R62, R76, R77) directly facing each
    fibril's solvent-exposed anionic surface (7Q4B: H13-K16/E22-D23; 8QN6: D1-E3-D7/E22-D23)
  - Seats surface-to-surface via 80 ps gentle harmonic pull (r0 = 0.75 nm between surface CA
    centroids, k_pull = 500 kJ/mol/nm^2), then turns k_pull = 0.0 COMPLETELY OFF for 100 ps
    unrestrained relaxation + 200 ps unrestrained MM-GBSA & contact-map production!
  - 4 TREM2 variants x 2 fibrils x n = 8 replicates = 64 trajectories (~95-110 min on Kaggle T4)
"""
import os, gzip, shutil, time, math, urllib.request, zipfile
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, mannwhitneyu
from scipy.spatial.distance import cdist
from openmm.app import *
from openmm import *
from openmm.unit import *

os.makedirs("trem2_seated_results", exist_ok=True)
STD_AA = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
          "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"}

N_REPS    = 8
GUIDED_PS = 80.0
RELAX_PS  = 100.0
PROD_PS   = 200.0
DT_FS     = 3.0

TREM2_BASIC_PATCH = {46, 47, 62, 76, 77}
FIBRIL_TARGET_RES = {
    "7Q4B": {13, 14, 15, 16, 22, 23},
    "8QN6": {1, 3, 5, 7, 11, 22, 23},
}

VARIANTS = {
    "TREM2_WT":             {},
    "TREM2_R47H":           {47: "HIS"},
    "TREM2_R62A_R76A":      {62: "ALA", 76: "ALA"},
    "TREM2_W44S_L71S_F74S": {44: "SER", 71: "SER", 74: "SER"},
}


def download_structures():
    for pid, url in [
        ("5UD7.cif", "https://files.rcsb.org/download/5UD7.cif"),
        ("7Q4B.cif", "https://files.rcsb.org/download/7Q4B.cif"),
        ("8QN6-assembly1.cif.gz", "https://files.rcsb.org/download/8QN6-assembly1.cif.gz"),
    ]:
        if not os.path.exists(pid):
            urllib.request.urlretrieve(url, pid)
    if not os.path.exists("8QN6.cif"):
        with gzip.open("8QN6-assembly1.cif.gz", "rb") as f_in, open("8QN6.cif", "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)


def add_cterm_oxt(top, new_res, amap, new_pos):
    if "OXT" in amap:
        top.addAtom("OXT", Element.getBySymbol("O"), new_res)
        new_pos.append(amap["OXT"])
    elif "C" in amap and "CA" in amap and "O" in amap:
        v1 = amap["C"] - amap["CA"]; v1 /= (np.linalg.norm(v1) + 1e-8)
        v2 = amap["C"] - amap["O"];  v2 /= (np.linalg.norm(v2) + 1e-8)
        bis = v1 + v2; bis /= (np.linalg.norm(bis) + 1e-8)
        top.addAtom("OXT", Element.getBySymbol("O"), new_res)
        new_pos.append(amap["C"] + 0.125 * bis)


def load_clean_fibril_slab(pdb_id, max_chains=4):
    pdbx = PDBxFile(f"{pdb_id}.cif")
    pos_nm = np.array([[p.x, p.y, p.z] for p in pdbx.positions.value_in_unit(nanometer)])
    kept_chains, kept_coms = [], []
    for ch in pdbx.topology.chains():
        std_res = [r for r in ch.residues() if r.name in STD_AA]
        if len(std_res) < 20:
            continue
        idx = [a.index for r in std_res for a in r.atoms() if a.element is not None and a.element.symbol != "H"]
        if not idx:
            continue
        com = pos_nm[idx].mean(axis=0)
        if any(np.linalg.norm(com - kc) < 0.25 for kc in kept_coms):
            continue
        kept_chains.append((ch, std_res))
        kept_coms.append(com)

    coms_arr = np.array(kept_coms)
    axis = int(np.argmax(coms_arr.var(axis=0)))
    order = np.argsort(coms_arr[:, axis])
    mid = max(0, (len(order) - max_chains) // 2)
    chosen = [kept_chains[i] for i in order[mid:mid + max_chains]]

    top = Topology()
    new_pos = []
    for ch_idx, (_, std_res) in enumerate(chosen):
        new_ch = top.addChain(chr(65 + ch_idx))
        for r_idx, res in enumerate(std_res):
            new_res = top.addResidue(res.name, new_ch, res.id)
            amap = {}
            for a in res.atoms():
                if a.element is None or a.element.symbol == "H":
                    continue
                amap[a.name] = pos_nm[a.index]
                if a.name == "OXT":
                    continue
                top.addAtom(a.name, a.element, new_res)
                new_pos.append(pos_nm[a.index])
            if r_idx == len(std_res) - 1:
                add_cterm_oxt(top, new_res, amap, new_pos)
    top.createStandardBonds()
    return top, np.array(new_pos)


def build_trem2_with_hydrogens(ff, mut_dict):
    pdbx = PDBxFile("5UD7.cif")
    pos_nm = np.array([[p.x, p.y, p.z] for p in pdbx.positions.value_in_unit(nanometer)])
    chA = list(pdbx.topology.chains())[0]
    std_list = [r for r in chA.residues() if r.name in STD_AA]

    top = Topology()
    new_ch = top.addChain("T")
    new_pos = []
    for r_idx, res in enumerate(std_list):
        rid = int(res.id)
        target_name = mut_dict.get(rid, res.name)
        is_mut = (rid in mut_dict)
        new_res = top.addResidue(target_name, new_ch, res.id)
        amap = {a.name: pos_nm[a.index] for a in res.atoms() if a.element is not None and a.element.symbol != "H"}
        if not is_mut:
            for a in res.atoms():
                if a.element is None or a.element.symbol == "H" or a.name == "OXT":
                    continue
                top.addAtom(a.name, a.element, new_res)
                new_pos.append(pos_nm[a.index])
        else:
            for aname in ["N", "CA", "C", "O", "CB"]:
                if aname in amap:
                    top.addAtom(aname, Element.getBySymbol(aname[0]), new_res)
                    new_pos.append(amap[aname])
            if target_name == "SER" and "CB" in amap and "CG" in amap:
                v = amap["CG"] - amap["CB"]; v /= np.linalg.norm(v)
                top.addAtom("OG", Element.getBySymbol("O"), new_res)
                new_pos.append(amap["CB"] + 0.143 * v)
            elif target_name == "HIS" and "CB" in amap and "CG" in amap and "CD" in amap:
                cb, cg, cd = amap["CB"], amap["CG"], amap["CD"]
                e1 = (cg - cb); e1 /= np.linalg.norm(e1)
                e2 = (cd - cg) - np.dot(cd - cg, e1) * e1
                e2 /= (np.linalg.norm(e2) + 1e-8)
                ring = {
                    "CG":  cg,
                    "ND1": cg + 0.081 * e1 + 0.111 * e2,
                    "CD2": cg + 0.080 * e1 - 0.110 * e2,
                    "CE1": cg + 0.210 * e1 + 0.068 * e2,
                    "NE2": cg + 0.210 * e1 - 0.068 * e2,
                }
                for aname, coord in ring.items():
                    top.addAtom(aname, Element.getBySymbol("N" if aname.startswith("N") else "C"), new_res)
                    new_pos.append(coord)
        if r_idx == len(std_list) - 1:
            add_cterm_oxt(top, new_res, amap, new_pos)

    top.createStandardBonds()
    mod = Modeller(top, np.array(new_pos) * nanometer)
    mod.addHydrogens(ff, variants=["HIE" if r.name == "HIS" else None for r in mod.topology.residues()])
    return mod.topology, np.array([[p.x, p.y, p.z] for p in mod.positions.value_in_unit(nanometer)])


def random_rotation_matrix(rng, max_deg=18.0):
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
    ang = np.deg2rad(rng.uniform(-max_deg, max_deg))
    c, s = np.cos(ang), np.sin(ang)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def build_seated_complex_and_score(ff, pid, fib_top, fib_pos, t2_top, t2_pos, rng, rep_idx):
    f_pos = fib_pos - fib_pos.mean(axis=0)
    f_atoms = list(fib_top.atoms())
    # Pick target anionic surface on one protofilament flank (chain A/C side)
    target_rids = FIBRIL_TARGET_RES[pid]
    f_surf_idx = [a.index for a in f_atoms if a.name == "CA" and int(a.residue.id) in target_rids]
    # Use the most outward-facing half of target residues to pick one clean outer flank!
    f_surf_pts = f_pos[f_surf_idx]
    # Pick outward normal from fibril COM to the first chain's target epitope
    ch0_idx = [a.index for a in f_atoms if a.residue.chain.index in (0, 2) and a.name == "CA" and int(a.residue.id) in target_rids]
    if not ch0_idx:
        ch0_idx = f_surf_idx
    ep_com = f_pos[ch0_idx].mean(axis=0)
    out_dir = ep_com / (np.linalg.norm(ep_com) + 1e-8)

    # Orient TREM2 Basic Patch (R46, R47, R62, R76, R77) directly toward the fibril anionic flank (-out_dir)
    t_atoms = list(t2_top.atoms())
    bp_idx = [a.index for a in t_atoms if int(a.residue.id) in TREM2_BASIC_PATCH]
    t_pos = t2_pos - t2_pos.mean(axis=0)
    bp_vec = t_pos[bp_idx].mean(axis=0); bp_vec /= np.linalg.norm(bp_vec)

    target_vec = -out_dir
    v = np.cross(bp_vec, target_vec)
    s = np.linalg.norm(v); c = float(np.dot(bp_vec, target_vec))
    if s < 1e-6:
        R_align = np.eye(3) if c > 0 else -np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R_align = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2))
    # Add diverse replicate spin around out_dir + slight tilt (15 deg)
    spin_ang = 2.0 * np.pi * rep_idx / N_REPS
    K_spin = np.array([[0, -out_dir[2], out_dir[1]], [out_dir[2], 0, -out_dir[0]], [-out_dir[1], out_dir[0], 0]])
    R_spin = np.eye(3) + np.sin(spin_ang) * K_spin + (1 - np.cos(spin_ang)) * (K_spin @ K_spin)
    t_rot = ((t_pos @ R_align.T) @ R_spin.T) @ random_rotation_matrix(rng, max_deg=15.0).T

    # Place TREM2 directly outside ep_com at clean non-clashing clearance (d_min >= 0.38 nm)
    shift = 0.8
    while True:
        cand = ep_com + t_rot + shift * out_dir
        if float(cdist(f_pos[::2], cand[::2]).min()) >= 0.38:
            t_placed = cand
            break
        shift += 0.12

    mod = Modeller(fib_top, f_pos * nanometer)
    mod.add(t2_top, t_placed * nanometer)
    comb_top, comb_pos = mod.topology, mod.positions
    n_fib_atoms = fib_top.getNumAtoms()

    sys_c = ff.createSystem(
        comb_top, nonbondedMethod=NoCutoff, constraints=HBonds,
        hydrogenMass=3.0 * amu,
        implicitSolventKappa=1.27 / nanometer, soluteDielectric=1.0, solventDielectric=78.5
    )

    # Restrain fibril CA atoms (k = 500 kJ/mol/nm^2)
    pos_rest = CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    pos_rest.addGlobalParameter("k", 500.0)
    for p in ("x0", "y0", "z0"): pos_rest.addPerParticleParameter(p)
    for a in comb_top.atoms():
        if a.index < n_fib_atoms and a.name == "CA":
            p0 = comb_pos[a.index].value_in_unit(nanometer)
            pos_rest.addParticle(a.index, [p0[0], p0[1], p0[2]])
    sys_c.addForce(pos_rest)

    # Surface-to-surface seating pull between fibril target epitope CA and TREM2 Basic Patch CA (r0 = 0.75 nm!)
    guide = CustomCentroidBondForce(2, "k_pull*max(0, distance(g1,g2)-r0)^2")
    guide.addGlobalParameter("k_pull", 500.0)
    guide.addGlobalParameter("r0", 0.75)
    g1 = guide.addGroup(ch0_idx)
    g2 = guide.addGroup([a.index for a in comb_top.atoms() if a.index >= n_fib_atoms and a.name == "CA" and int(a.residue.id) in TREM2_BASIC_PATCH])
    guide.addBond([g1, g2], [])
    sys_c.addForce(guide)

    integrator = LangevinMiddleIntegrator(310 * kelvin, 1.0 / picosecond, DT_FS * femtoseconds)
    plat = Platform.getPlatformByName("CUDA")
    sim = Simulation(comb_top, sys_c, integrator, plat)
    sim.context.setPositions(comb_pos)
    sim.minimizeEnergy(maxIterations=600)
    sim.context.setVelocitiesToTemperature(310 * kelvin, int(rng.integers(1, 100000)))

    # 80 ps guided seating -> turn OFF k_pull completely -> 100 ps free relaxation -> 200 ps production
    sim.step(int(GUIDED_PS * 1000 / DT_FS))
    sim.context.setParameter("k_pull", 0.0)
    sim.step(int(RELAX_PS * 1000 / DT_FS))

    def make_eval_ctx(top_obj):
        s_e = ff.createSystem(
            top_obj, nonbondedMethod=NoCutoff, constraints=None,
            implicitSolventKappa=1.27 / nanometer, soluteDielectric=1.0, solventDielectric=78.5
        )
        return Context(s_e, VerletIntegrator(0.001 * picoseconds), plat)

    ctx_c, ctx_f, ctx_t = make_eval_ctx(comb_top), make_eval_ctx(fib_top), make_eval_ctx(t2_top)
    fib_heavy = [(a.index, f"{a.residue.name}{a.residue.id}") for a in comb_top.atoms() if a.index < n_fib_atoms and a.element.symbol != "H"]
    t2_heavy  = [(a.index, f"{a.residue.name}{a.residue.id}") for a in comb_top.atoms() if a.index >= n_fib_atoms and a.element.symbol != "H"]
    fh_idx, fh_lbl = [x[0] for x in fib_heavy], [x[1] for x in fib_heavy]
    th_idx, th_lbl = [x[0] for x in t2_heavy],  [x[1] for x in t2_heavy]

    dgs, bound_hits, fib_contacts, t2_contacts = [], 0, Counter(), Counter()
    n_snaps = 20
    steps_per_snap = int((PROD_PS / n_snaps) * 1000 / DT_FS)

    for _ in range(n_snaps):
        sim.step(steps_per_snap)
        pos_now = sim.context.getState(getPositions=True).getPositions()
        xyz_nm = np.array([[p.x, p.y, p.z] for p in pos_now.value_in_unit(nanometer)])
        ctx_c.setPositions(pos_now)
        ctx_f.setPositions(pos_now[:n_fib_atoms])
        ctx_t.setPositions(pos_now[n_fib_atoms:])
        ec = ctx_c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        ef = ctx_f.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        et = ctx_t.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        dgs.append(ec - ef - et)

        dmat = cdist(xyz_nm[fh_idx], xyz_nm[th_idx])
        hit_f, hit_t = np.where(dmat < 0.45)
        if len(hit_f) > 0:
            bound_hits += 1
        for res_lbl in set(fh_lbl[i] for i in hit_f): fib_contacts[res_lbl] += 1
        for res_lbl in set(th_lbl[j] for j in hit_t): t2_contacts[res_lbl] += 1

    del ctx_c, ctx_f, ctx_t, sim
    return float(np.mean(dgs)), 100.0 * bound_hits / n_snaps, fib_contacts, t2_contacts


def main():
    t0 = time.time()
    download_structures()
    ff = ForceField("amber14-all.xml", "implicit/obc2.xml")

    fibrils = {}
    for pid in ["7Q4B", "8QN6"]:
        top_raw, pos_raw = load_clean_fibril_slab(pid, max_chains=4)
        mod = Modeller(top_raw, pos_raw * nanometer)
        mod.addHydrogens(ff, variants=["HIE" if r.name == "HIS" else None for r in mod.topology.residues()])
        f_pos = np.array([[p.x, p.y, p.z] for p in mod.positions.value_in_unit(nanometer)])
        fibrils[pid] = (mod.topology, f_pos)
        print(f"Prepared {pid}: {mod.topology.getNumAtoms():,} atoms")

    raw_rows, contact_rows = [], []
    rng = np.random.default_rng(20261220)

    for vname, muts in VARIANTS.items():
        t2_top, t2_pos = build_trem2_with_hydrogens(ff, muts)
        print(f"\n================ {vname} ({t2_top.getNumAtoms():,} atoms) ================")
        for pid in ["7Q4B", "8QN6"]:
            tc0 = time.time()
            rep_dgs, rep_bnd, agg_fib, agg_t2 = [], [], Counter(), Counter()
            for r in range(N_REPS):
                dg, bnd, fc, tc = build_seated_complex_and_score(ff, pid, fibrils[pid][0], fibrils[pid][1], t2_top, t2_pos, rng, r)
                rep_dgs.append(dg); rep_bnd.append(bnd); agg_fib.update(fc); agg_t2.update(tc)
                raw_rows.append({"Variant": vname, "Fibril": pid, "Replicate": r + 1, "dG_kcal_mol": round(dg, 2), "Bound_Pct": round(bnd, 1)})

            top_f = ", ".join(f"{k}:{100*v/(N_REPS*20):.0f}%" for k, v in agg_fib.most_common(6))
            top_t = ", ".join(f"{k}:{100*v/(N_REPS*20):.0f}%" for k, v in agg_t2.most_common(6))
            contact_rows.append({"Variant": vname, "Fibril": pid, "Bound_Pct": round(float(np.mean(rep_bnd)), 1), "Top_Fibril_Contacts": top_f, "Top_TREM2_Contacts": top_t})
            print(f"  {pid} | {vname:22s} | dG = {np.mean(rep_dgs):7.2f} +/- {np.std(rep_dgs, ddof=1):5.2f} kcal/mol | Bound={np.mean(rep_bnd):5.1f}% | {(time.time()-tc0)/60:.1f}m")
            print(f"       Fibril Contacts: [{top_f}]")
            print(f"       TREM2  Contacts: [{top_t}]")

            pd.DataFrame(raw_rows).to_csv("trem2_seated_results/trem2_seated_raw_64rep.csv", index=False)
            pd.DataFrame(contact_rows).to_csv("trem2_seated_results/trem2_seated_contacts_64rep.csv", index=False)

    df_raw = pd.DataFrame(raw_rows)
    summ_rows = []
    for vname in VARIANTS.keys():
        a = df_raw[(df_raw["Variant"] == vname) & (df_raw["Fibril"] == "7Q4B")]["dG_kcal_mol"].values
        b = df_raw[(df_raw["Variant"] == vname) & (df_raw["Fibril"] == "8QN6")]["dG_kcal_mol"].values
        ddg = float(a.mean() - b.mean())
        se = math.sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
        _, wp = ttest_ind(a, b, equal_var=False)
        _, mp = mannwhitneyu(a, b, alternative="two-sided")
        summ_rows.append({
            "Variant": vname,
            "Plaque_7Q4B_mean": round(float(a.mean()), 2), "Plaque_SD": round(float(a.std(ddof=1)), 2),
            "Vessel_8QN6_mean": round(float(b.mean()), 2), "Vessel_SD": round(float(b.std(ddof=1)), 2),
            "ddG_Plaque_minus_Vessel": round(ddg, 2),
            "CI95_lo": round(ddg - 2.15 * se, 2), "CI95_hi": round(ddg + 2.15 * se, 2),
            "Welch_p": round(float(wp), 4), "MWU_p": round(float(mp), 4),
        })
    df_s = pd.DataFrame(summ_rows)
    df_s.to_csv("trem2_seated_results/trem2_seated_summary_64rep.csv", index=False)
    print(f"\n================ FINAL SEATED TREM2 64-TRAJECTORY SUMMARY ({(time.time()-t0)/60:.1f} min) ================")
    print(df_s.to_string(index=False))

    with zipfile.ZipFile("trem2_seated_mmgbsa_results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in os.listdir("trem2_seated_results"):
            zf.write(os.path.join("trem2_seated_results", fn), arcname=f"trem2_seated_results/{fn}")
    print("\nALL DONE! Download trem2_seated_mmgbsa_results.zip")


if __name__ == "__main__":
    main()
