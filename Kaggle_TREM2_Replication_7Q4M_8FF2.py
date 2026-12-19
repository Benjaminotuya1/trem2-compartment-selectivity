"""
UPGRADE B — 30-Minute Kaggle T4 Independent Polymorph Replication + Energy Decomposition
Tests TREM2_WT (5UD7) on a SECOND independent patient-derived cryo-EM pair:
  - 7Q4M (Parenchymal Plaque Abeta42 Type II, Yang et al. Science 2022)
  - 8FF2 (Meningocortical Vascular CAA Abeta40, Ghosh et al. EMBO Rep 2023)
x n = 8 independent replicates per fibril (16 trajectories total, ~30-35 min on Kaggle T4)
PLUS exact decomposition into dG_total, dG_vdW (Lennard-Jones), and dG_elec+GB (Coulomb + OBC2)!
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

os.makedirs("trem2_rep_results", exist_ok=True)
STD_AA = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
          "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"}

N_REPS    = 8
GUIDED_PS = 80.0
RELAX_PS  = 100.0
PROD_PS   = 200.0
DT_FS     = 3.0

TREM2_BASIC_PATCH = {46, 47, 62, 76, 77}
FIBRIL_TARGET_RES = {
    "7Q4M": {13, 14, 15, 16, 22, 23, 40, 41, 42},
    "8FF2": {1, 3, 5, 7, 11, 22, 23},
}


def download_structures():
    for fname, url in [
        ("5UD7.cif", "https://files.rcsb.org/download/5UD7.cif"),
        ("7Q4M.cif", "https://files.rcsb.org/download/7Q4M.cif"),
        ("8FF2.cif", "https://files.rcsb.org/download/8FF2.cif"),
    ]:
        if not os.path.exists(fname):
            urllib.request.urlretrieve(url, fname)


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


def build_trem2_wt(ff):
    pdbx = PDBxFile("5UD7.cif")
    pos_nm = np.array([[p.x, p.y, p.z] for p in pdbx.positions.value_in_unit(nanometer)])
    chA = list(pdbx.topology.chains())[0]
    std_list = [r for r in chA.residues() if r.name in STD_AA]
    top = Topology()
    new_ch = top.addChain("T")
    new_pos = []
    for r_idx, res in enumerate(std_list):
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


def make_decomposed_contexts(ff, top_obj, plat):
    """Returns (full_ctx, vdw_only_ctx) to decompose dG into dG_vdW and dG_elec+GB."""
    s_full = ff.createSystem(
        top_obj, nonbondedMethod=NoCutoff, constraints=None,
        implicitSolventKappa=1.27 / nanometer, soluteDielectric=1.0, solventDielectric=78.5
    )
    # Build vdW-only system (zero all charges & remove GB force)
    s_vdw = ff.createSystem(
        top_obj, nonbondedMethod=NoCutoff, constraints=None,
        implicitSolventKappa=1.27 / nanometer, soluteDielectric=1.0, solventDielectric=78.5
    )
    for fi in reversed(range(s_vdw.getNumForces())):
        frc = s_vdw.getForce(fi)
        if isinstance(frc, NonbondedForce):
            for pi in range(frc.getNumParticles()):
                q, sig, eps = frc.getParticleParameters(pi)
                frc.setParticleParameters(pi, 0.0, sig, eps)
            for ei in range(frc.getNumExceptions()):
                p1, p2, qp, sig, eps = frc.getExceptionParameters(ei)
                frc.setExceptionParameters(ei, p1, p2, 0.0, sig, eps)
        elif "GB" in type(frc).__name__ or "CustomGB" in type(frc).__name__:
            s_vdw.removeForce(fi)
    return (
        Context(s_full, VerletIntegrator(0.001 * picoseconds), plat),
        Context(s_vdw,  VerletIntegrator(0.001 * picoseconds), plat),
    )


def run_replicate(ff, pid, fib_top, fib_pos, t2_top, t2_pos, rng, rep_idx):
    f_pos = fib_pos - fib_pos.mean(axis=0)
    f_atoms = list(fib_top.atoms())
    target_rids = FIBRIL_TARGET_RES[pid]
    ch0_idx = [a.index for a in f_atoms if a.residue.chain.index in (0, 2) and a.name == "CA" and int(a.residue.id) in target_rids]
    if not ch0_idx:
        ch0_idx = [a.index for a in f_atoms if a.name == "CA" and int(a.residue.id) in target_rids]
    ep_com = f_pos[ch0_idx].mean(axis=0)
    out_dir = ep_com / (np.linalg.norm(ep_com) + 1e-8)

    t_atoms = list(t2_top.atoms())
    bp_idx = [a.index for a in t_atoms if int(a.residue.id) in TREM2_BASIC_PATCH]
    t_pos = t2_pos - t2_pos.mean(axis=0)
    bp_vec = t_pos[bp_idx].mean(axis=0); bp_vec /= np.linalg.norm(bp_vec)

    target_vec = -out_dir
    v = np.cross(bp_vec, target_vec)
    s = np.linalg.norm(v); c = float(np.dot(bp_vec, target_vec))
    R_align = (np.eye(3) if c > 0 else -np.eye(3)) if s < 1e-6 else (
        np.eye(3) + np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]) +
        (np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]) @ np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])) * ((1-c)/(s**2))
    )
    spin_ang = 2.0 * np.pi * rep_idx / N_REPS
    K_spin = np.array([[0,-out_dir[2],out_dir[1]],[out_dir[2],0,-out_dir[0]],[-out_dir[1],out_dir[0],0]])
    R_spin = np.eye(3) + np.sin(spin_ang) * K_spin + (1 - np.cos(spin_ang)) * (K_spin @ K_spin)
    t_rot = ((t_pos @ R_align.T) @ R_spin.T) @ random_rotation_matrix(rng, max_deg=15.0).T

    shift = 0.8
    while True:
        cand = ep_com + t_rot + shift * out_dir
        if float(cdist(f_pos[::2], cand[::2]).min()) >= 0.38:
            t_placed = cand; break
        shift += 0.12

    mod = Modeller(fib_top, f_pos * nanometer)
    mod.add(t2_top, t_placed * nanometer)
    comb_top, comb_pos = mod.topology, mod.positions
    n_fib_atoms = fib_top.getNumAtoms()

    sys_c = ff.createSystem(
        comb_top, nonbondedMethod=NoCutoff, constraints=HBonds, hydrogenMass=3.0 * amu,
        implicitSolventKappa=1.27 / nanometer, soluteDielectric=1.0, solventDielectric=78.5
    )
    pos_rest = CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    pos_rest.addGlobalParameter("k", 500.0)
    for p in ("x0", "y0", "z0"): pos_rest.addPerParticleParameter(p)
    for a in comb_top.atoms():
        if a.index < n_fib_atoms and a.name == "CA":
            p0 = comb_pos[a.index].value_in_unit(nanometer)
            pos_rest.addParticle(a.index, [p0[0], p0[1], p0[2]])
    sys_c.addForce(pos_rest)

    guide = CustomCentroidBondForce(2, "k_pull*max(0, distance(g1,g2)-r0)^2")
    guide.addGlobalParameter("k_pull", 500.0); guide.addGlobalParameter("r0", 0.75)
    g1 = guide.addGroup(ch0_idx)
    g2 = guide.addGroup([a.index for a in comb_top.atoms() if a.index >= n_fib_atoms and a.name == "CA" and int(a.residue.id) in TREM2_BASIC_PATCH])
    guide.addBond([g1, g2], []); sys_c.addForce(guide)

    plat = Platform.getPlatformByName("CUDA")
    sim = Simulation(comb_top, sys_c, LangevinMiddleIntegrator(310*kelvin, 1.0/picosecond, DT_FS*femtoseconds), plat)
    sim.context.setPositions(comb_pos)
    sim.minimizeEnergy(maxIterations=600)
    sim.context.setVelocitiesToTemperature(310 * kelvin, int(rng.integers(1, 100000)))

    sim.step(int(GUIDED_PS * 1000 / DT_FS))
    sim.context.setParameter("k_pull", 0.0)
    sim.step(int(RELAX_PS * 1000 / DT_FS))

    (c_full, c_vdw) = make_decomposed_contexts(ff, comb_top, plat)
    (f_full, f_vdw) = make_decomposed_contexts(ff, fib_top, plat)
    (t_full, t_vdw) = make_decomposed_contexts(ff, t2_top, plat)

    fib_heavy = [(a.index, f"{a.residue.name}{a.residue.id}") for a in comb_top.atoms() if a.index < n_fib_atoms and a.element.symbol != "H"]
    t2_heavy  = [(a.index, f"{a.residue.name}{a.residue.id}") for a in comb_top.atoms() if a.index >= n_fib_atoms and a.element.symbol != "H"]
    fh_idx, fh_lbl = [x[0] for x in fib_heavy], [x[1] for x in fib_heavy]
    th_idx, th_lbl = [x[0] for x in t2_heavy],  [x[1] for x in t2_heavy]

    dgs, dg_vdws, bound_hits, fib_c, t2_c = [], [], 0, Counter(), Counter()
    for _ in range(20):
        sim.step(int((PROD_PS / 20.0) * 1000 / DT_FS))
        pos_now = sim.context.getState(getPositions=True).getPositions()
        xyz_nm = np.array([[p.x, p.y, p.z] for p in pos_now.value_in_unit(nanometer)])
        for ctx, p_sub in [(c_full, pos_now), (c_vdw, pos_now), (f_full, pos_now[:n_fib_atoms]),
                           (f_vdw, pos_now[:n_fib_atoms]), (t_full, pos_now[n_fib_atoms:]), (t_vdw, pos_now[n_fib_atoms:])]:
            ctx.setPositions(p_sub)
        ef_c = c_full.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        ef_f = f_full.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        ef_t = t_full.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        ev_c = c_vdw.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        ev_f = f_vdw.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        ev_t = t_vdw.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilocalories_per_mole)
        dgs.append(ef_c - ef_f - ef_t)
        dg_vdws.append(ev_c - ev_f - ev_t)

        dmat = cdist(xyz_nm[fh_idx], xyz_nm[th_idx])
        hf, ht = np.where(dmat < 0.45)
        if len(hf) > 0: bound_hits += 1
        for rl in set(fh_lbl[i] for i in hf): fib_c[rl] += 1
        for rl in set(th_lbl[j] for j in ht): t2_c[rl] += 1

    del c_full, c_vdw, f_full, f_vdw, t_full, t_vdw, sim
    dg_tot = float(np.mean(dgs)); dg_v = float(np.mean(dg_vdws))
    return dg_tot, dg_v, dg_tot - dg_v, 100.0 * bound_hits / 20.0, fib_c, t2_c


def main():
    t0 = time.time()
    download_structures()
    ff = ForceField("amber14-all.xml", "implicit/obc2.xml")
    t2_top, t2_pos = build_trem2_wt(ff)
    rng = np.random.default_rng(20261221)
    rows, c_rows = [], []

    for pid in ["7Q4M", "8FF2"]:
        tc0 = time.time()
        top_raw, pos_raw = load_clean_fibril_slab(pid, max_chains=4)
        mod = Modeller(top_raw, pos_raw * nanometer)
        mod.addHydrogens(ff, variants=["HIE" if r.name == "HIS" else None for r in mod.topology.residues()])
        f_pos = np.array([[p.x, p.y, p.z] for p in mod.positions.value_in_unit(nanometer)])
        print(f"\n================ {pid} ({mod.topology.getNumAtoms():,} atoms) ================")
        dgs, vdws, elecs, bnds, agg_f, agg_t = [], [], [], [], Counter(), Counter()
        for r in range(N_REPS):
            dtot, dvdw, delec, bnd, fc, tc = run_replicate(ff, pid, mod.topology, f_pos, t2_top, t2_pos, rng, r)
            dgs.append(dtot); vdws.append(dvdw); elecs.append(delec); bnds.append(bnd)
            agg_f.update(fc); agg_t.update(tc)
            rows.append({"Fibril": pid, "Replicate": r+1, "dG_total": round(dtot,2), "dG_vdW": round(dvdw,2), "dG_elec_GB": round(delec,2), "Bound_Pct": round(bnd,1)})
        tf = ", ".join(f"{k}:{100*v/(N_REPS*20):.0f}%" for k, v in agg_f.most_common(6))
        tt = ", ".join(f"{k}:{100*v/(N_REPS*20):.0f}%" for k, v in agg_t.most_common(6))
        c_rows.append({"Fibril": pid, "Bound_Pct": round(float(np.mean(bnds)),1), "Top_Fibril_Contacts": tf, "Top_TREM2_Contacts": tt})
        print(f"  {pid} | dG_tot={np.mean(dgs):.2f}+/-{np.std(dgs,ddof=1):.2f} | vdW={np.mean(vdws):.2f} | Elec+GB={np.mean(elecs):.2f} | Bound={np.mean(bnds):.1f}% | {(time.time()-tc0)/60:.1f}m")
        print(f"       Fibril Contacts: [{tf}]")
        print(f"       TREM2  Contacts: [{tt}]")

    df = pd.DataFrame(rows)
    df.to_csv("trem2_rep_results/trem2_replication_7q4m_8ff2_raw.csv", index=False)
    pd.DataFrame(c_rows).to_csv("trem2_rep_results/trem2_replication_contacts.csv", index=False)
    a = df[df["Fibril"]=="7Q4M"]["dG_total"].values; b = df[df["Fibril"]=="8FF2"]["dG_total"].values
    ddg = float(a.mean()-b.mean()); se = math.sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
    _, wp = ttest_ind(a, b, equal_var=False); _, mp = mannwhitneyu(a, b)
    print(f"\n=== INDEPENDENT POLYMORPH REPLICATION SUMMARY ({(time.time()-t0)/60:.1f} min) ===")
    print(f"7Q4M (Plaque Type II): {a.mean():.2f} +/- {a.std(ddof=1):.2f} kcal/mol")
    print(f"8FF2 (CAA Abeta40)   : {b.mean():.2f} +/- {b.std(ddof=1):.2f} kcal/mol")
    print(f"ddG (7Q4M - 8FF2)    : {ddg:.2f} (95% CI {ddg-2.15*se:.2f} to {ddg+2.15*se:.2f}) | Welch p={wp:.4f} | MWU p={mp:.4f}")
    with zipfile.ZipFile("trem2_rep_7q4m_8ff2.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in os.listdir("trem2_rep_results"):
            zf.write(os.path.join("trem2_rep_results", fn), arcname=f"trem2_rep_results/{fn}")
    print("ALL DONE! Download trem2_rep_7q4m_8ff2.zip")

if __name__ == "__main__":
    main()
