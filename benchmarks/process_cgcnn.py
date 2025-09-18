import numpy as np
import pandas as pd
import os
from pymatgen.core import Structure
from tqdm import tqdm
import json
from pymatgen.core.periodic_table import Element
import multiprocessing as mp

def minmax_target(targets):
    min_target = np.min(targets)
    max_target = np.max(targets)
    targets = np.array(targets)
    targets = (targets - min_target) / (max_target - min_target)
    print("min target", min_target)
    print("max target", max_target)
    
    return targets


def log_target(targets, scale_factor=1): #1000 for lza, 0.05 for coremof
    import math
    targets = np.array(targets) * scale_factor
    targets = np.array(targets) + 1
    targets = [math.log(x) for x in targets]
    
    return np.array(targets)

def make_element_list(structures, retrun_count=False):
    elements = set()
    for structure in structures:
        for site in structure:
            elements.add(site.specie)
    sorted_elements = sorted(elements, key=lambda el: el.Z)
    if retrun_count:
        element_count_dict = {el: 0 for el in sorted_elements}
        for structure in structures:
            element_if_in_structure = {el: 0 for el in sorted_elements}
            for site in structure:
                element_if_in_structure[site.specie] = 1
            for el in sorted_elements:
                element_count_dict[el] += element_if_in_structure[el]
        return [el.symbol for el in sorted_elements], element_count_dict
    else:
        return [el.symbol for el in sorted_elements]
 
def get_element_onehot(element, element_list):
    onehot = np.zeros(len(element_list))
    onehot[element_list.index(element)] = 1
    return onehot
   
def pal_process_function(fn, args, cores):
    with mp.Pool(cores) as pool:
        result = list(tqdm(pool.imap(fn, args), total=len(args)))
    return result

def process_cif(cif):
        return Structure.from_str(cif, fmt="cif")
    
if __name__ == "__main__":
    
    # cif_export_dir = "data/cgcnn_coremof_cc"
    cif_export_dir = "data/cgcnn_mof_cc"
    
    if not os.path.exists(cif_export_dir):
        os.makedirs(cif_export_dir)
    
    target_name_dicts = pd.read_csv('data/coremof/targets_names_cifs.mof.clean.cc.csv')
    # target_name_dicts = pd.read_csv('data/iza/targets_names_cifs.std.csv')
    
    cifs = target_name_dicts['cifs']
    names = target_name_dicts['names']
    
    targets = target_name_dicts['targets']

    # targets = log_target(targets, scale_factor=0.05)
    # targets = minmax_target(targets)
    id_prop_csv_path = os.path.join(cif_export_dir, "id_prop.csv")
    data_dict = {'names': names, 'targets': targets}
    
    # targets_N2 = target_name_dicts['targets_N2']
    # targets_CO2 = target_name_dicts['targets_CO2']
    # id_prop_csv_path = os.path.join(cif_export_dir, "id_prop.csv")
    # data_dict = {'names': names, 'targets_CO2': targets_CO2, 'targets_N2': targets_N2}
    
    df = pd.DataFrame(data_dict)

    # remove the header    
    df.to_csv(id_prop_csv_path, index=False, header=False)
    
    # make atom_init.json
    structures = []

    structures = pal_process_function(process_cif, cifs, 16)
        
    elements = make_element_list(structures)

    element_onehot_dict = {}
    for element in elements:
        element_onehot_dict[Element(element).Z] = get_element_onehot(element, elements).tolist()
    
    atom_init_json_path = os.path.join(cif_export_dir, "atom_init.json")
    json.dump(element_onehot_dict, open(atom_init_json_path, "w"))
        

    # export cif strings to files
    for i, cif in enumerate(cifs):
        cif_path = os.path.join(cif_export_dir, str(names[i]) + ".cif")
        structures[i].to(fmt="cif", filename=cif_path)
    
    