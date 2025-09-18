import numpy as np
from pymatgen.core import Structure
from tqdm import tqdm
import matplotlib.pyplot as plt
import warnings
from utils import get_element_onehot_pure_silica, find_neighbor_atoms, get_evenly_spaced_points
from utils import filter_non_ordered_structure, get_random_points, get_element_onehot
from utils import polt_3d_points
from data import MOFDataset
import multiprocessing as mp
import pandas as pd

def pal_process_function(fn, args, cores):
    with mp.Pool(cores) as pool:
        result = list(tqdm(pool.imap(fn, args), total=len(args)))
    return result

def process_cif(cif_name):
        return Structure.from_file("data/iza/Zeolite_cif/"+cif_name+".cif")
    
df = pd.read_csv('data/iza/targets_names_cifs.per_gram.csv')

cifs = df["cifs"]
cif_names = df["names"]
targets = df["targets"]

structures = []
radius = 5.0

structures = pal_process_function(process_cif, cif_names, 16)
structures, preserve_idx = filter_non_ordered_structure(structures)

targets = np.array(targets)[preserve_idx]
cif_names = np.array(cif_names)[preserve_idx]
cifs = np.array(cifs)[preserve_idx]

atom_types = []
neighbor_lists = []
centers = []

# print(element_count_dict)

print("Number of structures:", len(structures))

gap = 3.0
element_list = ["Si", "O"]
for structure in tqdm(structures):
    points = get_evenly_spaced_points(structure, gap)
    neighbors_coords, neighbors_elements = find_neighbor_atoms(structure, points, radius)
        
    neighbor_lists.append(neighbors_coords)
    atp = []
    for elements in neighbors_elements:
        atp.append(np.array([get_element_onehot(element, element_list) for element in elements]))
    atom_types.append(atp)
    centers.append(points)

dataset = MOFDataset(neighbor_lists, atom_types ,targets.reshape(-1,1), cif_names, np.array(element_list), centers)

import joblib
joblib.dump(dataset, "data/iza/dataset_zeolite_onehot_r5s3.per_gram.std.pkl")