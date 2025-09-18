from moleculetda.structure_to_vectorization import structure_to_pd
import matplotlib.pyplot as plt
from moleculetda.vectorize_pds import PersImage, pd_vectorization
import numpy as np
import pandas as pd

def run_test():
    from moleculetda.plotting import plot_pers_images
    from moleculetda.plotting import plot_pds
    filename = 'zeolite_cif/AEI-0.cif'

    # return a dict containing persistence diagrams for different dimensions (1d - channels, 2d - voids)
    arr_dgms = structure_to_pd(filename, supercell_size=20)

    # plot out the 1d and 2d diagrams
    dgm_1d = arr_dgms['dim1']
    dgm_2d = arr_dgms['dim2']

    print(dgm_1d)
    print(dgm_2d)
    plot_pds(dgm_1d, dgm_2d)

    plt.savefig('pds.png')


    pim = PersImage(spread=0.15,
                pixels=[50, 50],
                weighting_type = 'identity')

    # get both the 1d and 2d representations
    images = []
    for dim in [1, 2]:
        dgm = arr_dgms[f"dim{dim}"]
        images.append(pd_vectorization(dgm, spread=0.15, weighting='identity', pixels=[50, 50]))

    print(images[0].shape)

    plot_pers_images(images, arr_dgms)
    plt.savefig('pers_images.png')


import torch
from torch.utils.data import Dataset, DataLoader, Subset
import pickle
import joblib
from torch import nn
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class homoDataset(Dataset):
    def __init__(self, cif_paths, names, targets, supercell_size=20):
        self.cif_paths = cif_paths
        self.targets = targets
        self.names = names
        self.supercell_size = supercell_size
        self.homos = []
        
        delete_id = []
        for i, cif_path in enumerate(tqdm(cif_paths)):
            arr_dgms = structure_to_pd(cif_path, supercell_size=20)
            
            try:
                # plot out the 1d and 2d diagrams
                dgm_1d = arr_dgms['dim1']
                dgm_2d = arr_dgms['dim2']
            except:
                delete_id.append(i)
                self.homos.append(np.zeros((3,3)))
                continue
            

            if len(dgm_1d) == 0 or len(dgm_2d) ==0:
                delete_id.append(i)
                self.homos.append(np.zeros((3,3)))
                continue

            pim = PersImage(spread=0.15,
                        pixels=[50, 50],
                        weighting_type = 'identity')

            # get both the 1d and 2d representations
            images = []
            for dim in [1, 2]:
                dgm = arr_dgms[f"dim{dim}"]
                images.append(pd_vectorization(dgm, spread=0.15, weighting='identity', pixels=[50, 50]))

            images = np.array(images)
            self.homos.append(images)
        
        self.homos = [homo for (i, homo) in enumerate(self.homos) if i not in delete_id ]
        self.names = [name for (i, name) in enumerate(self.names) if i not in delete_id ]
        self.targets = [target for (i, target) in enumerate(self.targets) if i not in delete_id ]
        self.cif_paths = [cifp for (i, cifp) in enumerate(self.cif_paths) if i not in delete_id ]
        
    def __len__(self):
        return len(self.homos)

    def __getitem__(self, idx):
        return self.homos[idx], self.targets[idx], self.names[idx] 
    
    def draw_distribution(self, i, fname="eng_bar.png"):
        plt.bar(np.linspace(self.minEng, self.maxEng, self.bar_number), self.eng_bars[i])
        plt.savefig(fname)
    
    def save_into_folder(self, folder_name="data/homology"):
        # save self.homos into multiple npy files with self.names as the filename
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)
        for i, homo in enumerate(self.homos):
            file_path = os.path.join(folder_name, f"{self.names[i]}.npy")
            
            np.save(file_path, homo)


    
if __name__ == "__main__":
    # load datasets containing targets
    target_name_dicts = pd.read_csv('data/coremof/targets_names_cifs.mix.clean.per_mass.csv')
    # cif_roots = ['data/Zeolite_cif']
    
    
    # target_name_dicts = pd.read_csv('datasets/targets_names_cifs.mof.clean.csv')
    # target_name_dicts = pd.read_csv('data/coremof/targets_names_cifs.mix.clean.cc.csv')
    cif_roots = ['data/coremof_clean']
    
    names = target_name_dicts['names']
    cifs = target_name_dicts['cifs']

    # targets = target_name_dicts['targets']

    targets_N2 = target_name_dicts['targets_N2'].values
    targets_CO2 = target_name_dicts['targets_CO2'].values
    targets = np.stack([targets_CO2, targets_N2], axis=1)

    print(len(targets))
    
    cif_paths = []
    for cifr in cif_roots:
        cif_files = os.listdir(cifr)
        cif_files = [cif for cif in cif_files if cif.endswith('.cif')]
        for cif in cif_files:
            cif_paths.append(os.path.join(cifr, cif))
    
    cif_names = [cif_path.split('/')[-1][:-4] for cif_path in cif_paths]

    selected_cif_paths = []
    for i in range(len(names)):
        # print(names[i])
        cif_id = cif_names.index(str(names[i]))
        selected_cif_paths.append(cif_paths[cif_id])
    
    print(names[:10])
    print(selected_cif_paths[:10])
    print(len(selected_cif_paths))
    print(len(names))

    targets = torch.tensor(targets)

    dataset = homoDataset(selected_cif_paths, names, targets)

    # dataset.save_into_folder(folder_name="data/coremof/homology")
    joblib.dump(dataset, "data/coremof/homology.mix.per_gram.pkl")
    # with open("data/homology.60k.pkl", "wb") as f:
    #     pickle.dump(dataset, f)

