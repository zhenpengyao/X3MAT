import numpy as np
from pymatgen.core import Structure
from tqdm import tqdm
from utils import make_element_list, get_element_onehot, find_neighbor_atoms, get_evenly_spaced_points, shrink_structure
from data import MOFDataset
import multiprocessing as mp
import pandas as pd
import joblib
import pickle

def pal_process_function(fn, args, cores):
    with mp.Pool(cores) as pool:
        result = list(tqdm(pool.imap(fn, args), total=len(args)))
    return result


def process_cif(cif):
    return Structure.from_str(cif, fmt="cif")


def process_structure(structure):
    points = get_evenly_spaced_points(structure, GAP)
    neighbors_coords, neighbors_elements = find_neighbor_atoms(structure, points, RADIUS)
    atom_types = [np.array([get_element_onehot(el, ELEMENT_LIST) for el in elems])
                  for elems in neighbors_elements]
    return neighbors_coords, atom_types, points

if __name__ == "__main__":

    # df = pd.read_csv("data/coremof/targets_names_cifs.mof.clean.per_vol.csv")
    df = pd.read_csv("data/coremof/targets_names_cifs.mix.clean.per_vol.csv")
    # df = pd.read_csv("data/qmof/targets_names_cifs.all.csv")
    
    cifs = df["cifs"].tolist()
    cif_names = df["names"].tolist()

    # # N2 and bandgap task
    # targets = df["targets"].values
    # targets = targets.reshape((-1,1))
    
    # mix adsorption task
    targets_N2 = df["targets_N2"].values
    targets_CO2 = df["targets_CO2"].values
    targets = np.array([[targets_CO2[i], targets_N2[i]] for i in range(len(targets_N2)) ])

    print(targets.shape)

    # constants
    CORES = 8
    RADIUS = 6.0
    GAP = 3.8

    # process CIF strings into Structures in parallel
    structures = pal_process_function(process_cif, cifs, CORES)

    # optionally shrink structures
    structures = pal_process_function(shrink_structure, structures, CORES)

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

    # save
    joblib.dump(
    dataset, 
    "data/coremof/dataset_mix_onehot_r6s4.per_vol.shrink.pkl",
        compress=("zlib", 3),
        protocol=pickle.HIGHEST_PROTOCOL,
)

