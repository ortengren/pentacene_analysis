#!/usr/bin/env python

import numpy as np
import ase.io
import ase.neighborlist as nl
import networkx as nx
import metatensor
from ase import Atoms
from anisoap.representations import EllipsoidalDensityProjection
from anisoap.utils import ClebschGordanReal
from anisoap.asecg import CGRep as cg
import pickle


def separate_mols(frame):
    # build graph
    G = nx.Graph(nl.build_neighbor_list(frame).get_connectivity_matrix(sparse=False))
    separate_mols = nx.connected_components(G)
    return [cg.CGInfo(list(comp), "pentacene", "PC") for comp in separate_mols]


def get_cg_frame(frame):
    c_diameters1 = []
    c_diameters2 = []
    c_diameters3 = []
    cg_infos = separate_mols(frame)
    beads = []
    for bead in cg_infos:
        com = cg.get_center_of_mass(frame[bead.cg_indices])
        axes, quat = cg.get_quat_and_semiaxes(frame[bead.cg_indices])
        c_diameters1.append(axes[0])
        c_diameters2.append(axes[1])
        c_diameters3.append(axes[2])
        bead_frame = Atoms(positions=np.reshape(com, (1, -1)), cell=frame.cell, pbc=frame.pbc)
        bead_frame.arrays["quats"] = np.reshape(quat, (1, -1))
        bead_frame.arrays["c_diameter[1]"] = axes[0]
        bead_frame.arrays["c_diameter[2]"] = axes[1]
        bead_frame.arrays["c_diameter[3]"] = axes[2]
        beads.append(bead_frame)
    cg_frame = beads[0]
    for i in range(1, len(beads)):
        cg_frame.extend(beads[i])
    return cg_frame


def main():
    data_path = "pentacene_inputs/traj-pentacene.xyz"
    frames = ase.io.read(data_path, ":")
    ell_frames = []
    for frame in frames:
        ell_frames.append(get_cg_frame(frame))

    ase.io.write("output/wholemol_pentacenes_cg.xyz", ell_frames)

    lmax, nmax, gaussian, cutoff_radius = 9, 6, 1.5, 15.
    mycg = ClebschGordanReal(lmax)
    ANISOAP_HYPERS = {
        "max_angular": lmax,
        "max_radial": nmax,
        "radial_basis_name": "gto",
        "rotation_type": "quaternion",
        "rotation_key": "quats",
        "subtract_center_contribution": True,
        "radial_gaussian_width": gaussian,
        "cutoff_radius": cutoff_radius,
        "basis_rcond": 1e-8,
        "basis_tol": 1e-4,
    }
    calculator = EllipsoidalDensityProjection(**ANISOAP_HYPERS)
    rep_raw = calculator.transform(ell_frames)
    metatensor.save("output/wholemol_tm.npz", rep_raw)
    with open("output/wholemol_cg.pickle", "wb") as f:
        pickle.dump(mycg, f)


if __name__ == "__main__":
    main()