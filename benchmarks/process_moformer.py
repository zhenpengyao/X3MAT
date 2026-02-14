import pandas as pd
from tqdm import tqdm
import numpy as np
import math
from pymatgen.core import Structure

def minmax_target(targets):
    min_target = np.min(targets)
    max_target = np.max(targets)
    targets = np.array(targets)
    targets = (targets - min_target) / (max_target - min_target)
    print("min target", min_target)
    print("max target", max_target)
    return targets
        

def log_target(targets, scale):
    targets = np.array(targets) * scale # 1000 for zeolites
    targets = np.array(targets) + 1     
    targets = [math.log(x) for x in targets]
    return targets

if __name__ == "__main__":
    target_name_dicts = pd.read_csv('data/coremof/targets_names_cifs.mof.clean.per_vol.csv')
    # target_name_dicts = pd.read_csv('datasets/targets_names_cifs.mof.clean.csv')
    mofid_dict = pd.read_csv('data/coremof/coremof_mofid.csv')
    
    output_csv = 'data/coremof/coremof_moformer_dataset_mof.csv'
    
    names = target_name_dicts['names'].values
    cif_files = target_name_dicts['cifs'].values
    
    targets = target_name_dicts['targets'].values
    gas_mol_mass = np.array([28.0134], dtype=np.float32)  # N2 molar mass

    # targets = np.stack((target_name_dicts['targets_CO2'].values, target_name_dicts['targets_N2'].values), axis=1)
    # gas_mol_mass = np.array([44.0095, 28.0134], dtype=np.float32)  # CO2, N2 molar masses
   
    
    fnames = mofid_dict['Filename'].values
    fnames = [fname.split('.cif')[0] for fname in fnames]
    mofids = mofid_dict['MOFid'].values
    
    o_mofid = []
    o_targets = []
    densities = []

    error_count = 0
    for i in tqdm(range(len(names))):
        # if names[i] in fname.split('.cif')[0]:
        index = list(fnames).index(names[i])
        try:
            mofid = ''.join(mofids[index].split(' ')[1].split('"')) + "&&" + mofids[index].split(' ')[2].split(';')[0].split('MOFid-v1.')[1]
        except:
            mofid = "*"
        o_mofid.append(mofid)
        if mofid == "*":
            error_count += 1
        
        # ensure targets are in list format and final shape is (batch, 1) or (batch, num_labels)
        if not isinstance(targets[i], list):
            o_targets.append(float(targets[i]))
        else:
            o_targets.append([float(t) for t in targets[i]])
        structure = Structure.from_str(str(cif_files[i]), fmt="cif")
        dens = float(structure.density)
        if not (dens > 0):
            raise ValueError(f"Non-positive density for {names[i]}")
        densities.append(dens)

    o_dict = {
        'MOFid': o_mofid,
        'targets': o_targets,
        'density': densities,
        'gas_mol_mass': [gas_mol_mass.tolist()] * len(o_mofid),
    }
    
    o_df = pd.DataFrame(o_dict)
    
    # remove the header
    # o_df = o_df.drop_duplicates(subset=['MOFid', 'targets'])
    o_df = o_df.reset_index(drop=True)
    o_df.to_csv(output_csv, index=False)
    print(f"Data saved to {output_csv}")
    print(f"Errpror count: {error_count}")
    print(f"Total number of records: {len(o_df)}")
    
