import numpy as np
from pymatgen.core import Structure
from tqdm import tqdm
from utils import make_element_list, get_element_onehot, find_neighbor_atoms, get_evenly_spaced_points, shrink_structure
from data import MOFDataset
import multiprocessing as mp

def pal_process_function(fn, args, cores):
    with mp.Pool(cores) as pool:
        result = list(tqdm(pool.imap(fn, args), total=len(args)))
    return result

def process_cif(cif):
        return Structure.from_str(cif, fmt="cif")

import pickle
import pandas as pd
df = pd.read_csv("data/qmof/targets_names_cifs_qmof.all.csv")

cifs = df["cifs"].values
cif_names = df["names"].values
targets = df["targets"].values
structures = []
radius = 8

structures = pal_process_function(process_cif, cifs, 16)

# calculate the average atoms in the structures
atom_numbers = [len(s) for s in structures]
atom_numbers = np.array(atom_numbers)
print("Average number of atoms in the structures:", np.mean(atom_numbers))

structures = pal_process_function(shrink_structure, structures, 16)

# calculate the average atoms in the structures
atom_numbers = [len(s) for s in structures]
atom_numbers = np.array(atom_numbers)
print("Average number of atoms in the structures after shrink:", np.mean(atom_numbers))

atom_types = []
neighbor_lists = []
centers = []
element_list, element_count_dict = make_element_list(structures,retrun_count=True)

# print(element_count_dict)

print("Number of structures:", len(structures))
print("Number of elements:", len(element_list))

gap = 6 

for structure in tqdm(structures):
    points = get_evenly_spaced_points(structure, gap)
    neighbors_coords, neighbors_elements = find_neighbor_atoms(structure, points, radius)
    neighbor_lists.append(neighbors_coords)
    # print(neighbors_elements)
    atp = []
    for elements in neighbors_elements:
        atp.append(np.array([get_element_onehot(element, element_list) for element in elements]))
    atom_types.append(atp)
    centers.append(points)


dataset = MOFDataset(neighbor_lists, atom_types , targets, cif_names, cifs, element_list, centers)


import joblib
joblib.dump(
    dataset, 
    "data/qmof/dataset_qmof_onehot_r8s6.all.shrink.pkl",
        compress=("zlib", 3),
        protocol=pickle.HIGHEST_PROTOCOL,
)


