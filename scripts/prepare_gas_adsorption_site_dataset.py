import gc
import pickle
import numpy as np
from pymatgen.core import Structure
from tqdm import tqdm
from utils import (
    make_element_list,
    get_element_onehot,
    find_neighbor_atoms,
    get_evenly_spaced_points,
    shrink_structure,
)
from data import MOFDataset
import multiprocessing as mp
import pandas as pd
import joblib


ELEMENT_LIST: list[str] = []


def pal_process_function(fn, args, cores):
    with mp.Pool(cores) as pool:
        result = list(tqdm(pool.imap(fn, args), total=len(args)))
    return result


def process_cif(cif):
    return Structure.from_str(cif, fmt="cif")


def process_structure(structure):
    points = get_evenly_spaced_points(structure, GAP)
    neighbors_coords, neighbors_elements = find_neighbor_atoms(structure, points, RADIUS)
    atom_types = [
        np.array([get_element_onehot(el, ELEMENT_LIST) for el in elems])
        for elems in neighbors_elements
    ]
    return neighbors_coords, atom_types, points


if __name__ == "__main__":

    df = pd.read_csv("/root/autodl-tmp/datasets/targets_names_cifs.mof.clean.cc.csv")
    # df = pd.read_csv("data/coremof/targets_names_cifs.mix.clean.per_vol.csv")
    # df = pd.read_csv("datasets/targets_names_cifs.all.csv")
    
    cifs = df["cifs"].tolist()
    cif_names = df["names"].tolist()

    # N2 and bandgap task
    targets = df["targets"].values
    targets = targets.reshape((-1, 1))
    
    # # mix adsorption task
    # targets_N2 = df["targets_N2"].values
    # targets_CO2 = df["targets_CO2"].values
    # targets = np.array([[targets_CO2[i], targets_N2[i]] for i in range(len(targets_N2)) ])

    print(targets.shape)

    # constants
    CORES = 32
    RADIUS = 6.0
    GAP = 4.0
    MAX_NEIGH = 512
    GAS_MOL_MASS = [28.0134]

    # process CIF strings into Structures in parallel
    structures = pal_process_function(process_cif, cifs, CORES)

    # optionally shrink structures
    structures = pal_process_function(shrink_structure, structures, CORES)

    densities = [float(structure.density) for structure in structures]
    if any(d <= 0 for d in densities):
        raise ValueError("All structures must have positive density for per-gram metrics.")

    # make element list once
    ELEMENT_LIST, element_count_dict = make_element_list(structures, retrun_count=True)

    # parallel neighbor and type extraction
    results = pal_process_function(process_structure, structures, CORES)
    # unpack results
    neighbor_lists, atom_types, centers = zip(*results)
    neighbor_lists = list(neighbor_lists)
    atom_types = list(atom_types)
    centers = list(centers)

    # build dataset
    dataset = MOFDataset(neighbor_lists, atom_types, targets, cif_names, cifs, ELEMENT_LIST, centers)

    # dataset.cifs = cifs
    dataset.gas_mol_mass = GAS_MOL_MASS
    dataset.radius = RADIUS
    dataset.max_neighbors = MAX_NEIGH
    dataset.densities = densities
    for data_obj, cif_text, density in zip(dataset, cifs, densities):
        data_obj.cif = cif_text
        data_obj.density = float(density)

    print(ELEMENT_LIST)
    assert len(dataset) == len(cifs)
    # save
    joblib.dump(
        dataset,
        "datasets/dataset_mof_r6s4.nei2.shrink.pkl",
        compress=("zlib", 3),
        protocol=pickle.HIGHEST_PROTOCOL,
    )

    del dataset
    gc.collect()

