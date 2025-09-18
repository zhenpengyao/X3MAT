import numpy as np
import pandas as pd
import os
import multiprocessing as mp
from tqdm import tqdm
import joblib
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import math
import matplotlib.pyplot as plt
from torch import nn

class CNNModel(nn.Module):
    def __init__(self, conv1_out_channels, conv2_out_channels, fc1_out_features, target_features=1):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv2d(1, conv1_out_channels, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(conv1_out_channels, conv2_out_channels, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(conv2_out_channels * 8 , fc1_out_features) # TODO 4 ? 12 ?
        self.fc2 = nn.Linear(fc1_out_features, target_features)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        x = self.sigmoid(x)
        return x

class fourLayerMLPModel(nn.Module):
    # linear -> relu -> dropout -> linear -> relu -> linear -> relu -> linear
    def __init__(self, fc1_out_features, fc2_out_features, fc3_out_features, dropout_rate, target_features=1):
        super(fourLayerMLPModel, self).__init__()
        self.fc1 = nn.Linear(119, fc1_out_features)
        self.fc2 = nn.Linear(fc1_out_features, fc2_out_features)
        self.fc3 = nn.Linear(fc2_out_features, fc3_out_features)
        self.fc4 = nn.Linear(fc3_out_features, target_features)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x
    
class hist2dDataset(Dataset):
    def __init__(self, names, targets, hist):
        self.hist = hist
        self.targets = targets
        self.names = names
    
        
    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        hist = self.hist[idx]
        return hist, self.targets[idx], self.names[idx] 
    
    def draw_image(self, idx):
        plt.imshow(self.hist[idx, :, :])
        plt.colorbar()
        plt.show()
        print(self.targets[idx])
        print(self.names[idx])
        
    def draw_image_by_name(self, name):
        idx = np.where(self.names == name)[0][0]
        plt.imshow(self.hist[idx, :, :])
        plt.colorbar()
        plt.show()
        print(self.targets[idx])
        print(self.names[idx])
        
    def minmax_target(self):
        # print(sum(np.array(self.targets) > 25))
        # for i, t in enumerate(self.targets):
        #     if t > 25:
        #         self.targets[i] = 25
        self.min_target = np.min(self.targets)
        self.max_target = np.max(self.targets)
        self.targets = np.array(self.targets)
        self.targets = (self.targets - self.min_target) / (self.max_target - self.min_target)
        print("min target", self.min_target)
        print("max target", self.max_target)
            
    
    def log_target(self, scale):
        self.targets = np.array(self.targets) * scale # 1000 for zeolites
        self.targets = np.array(self.targets) + 1     
        self.targets = [math.log(x) for x in self.targets]

def get_2d_hist(grid_file, e_min_max, v_min_max, e_wid, v_wid):
    
    k2kjmol = 0.00831446 
    # histogram breaks for energy
    e_bins = np.arange(e_min_max[0], e_min_max[1] + e_wid, e_wid)
    # histogram breaks for energy gradient
    v_bins = np.arange(v_min_max[0], v_min_max[1] + v_wid, v_wid)
    
    # print(e_bins)
    # print(v_bins)
    # read_grid is defined in read_files.R, units [kJ/mol]
    df_grid = pd.read_csv(grid_file, sep='\t', usecols=[3, 4], dtype=float)
    
    df_grid = df_grid.apply(lambda x: x * k2kjmol)
    

    td_hist = np.zeros((len(e_bins)+1, len(v_bins)))
    # findInterval returns location of element in histogram breaks
    e_coord = np.digitize(df_grid.iloc[:, 0], e_bins) - 1
    v_coord = np.digitize(df_grid.iloc[:, 1], v_bins) - 1
    
    # print(len(e_coord))
    
    # double check 
    if len(e_coord) != len(v_coord):
        raise Exception("FATAL ERROR!")
    td_coord = np.column_stack((e_coord+1, v_coord))
    
    # print(td_coord.shape)
    # loop over all elements in the matrix
    for i in range(len(e_coord)):
        td_hist[td_coord[i,0],td_coord[i,1]] += 1
    
    # total number of points in the 2D map
    ngrid = np.sum(td_hist)
    # double check 
    if ngrid != len(df_grid.iloc[:, 0]):
        raise Exception("FATAL ERROR!")

    # normalize 2d histogram
    td_hist = td_hist/ngrid
    # double check 
    if not np.isclose(np.sum(td_hist), 1):
        raise Exception("SUM NOT TO 1!")
    
    # calculate grid points corresponding to the matrix element
    # x - row (energy)
    x = np.arange(e_min_max[0] - e_wid/2.0, e_min_max[1] + 2*e_wid/2.0, e_wid)
    # y - column (virial)
    y = np.arange(v_min_max[0] - v_wid/2.0, v_min_max[1] + v_wid/2.0, v_wid)  
    
    # print(td_hist)
    # print(td_hist.shape)
    # print(x.shape)
    # print(y.shape)
    
    return {'hist': td_hist, 'x': x, 'y': y, 'ngrid': ngrid, 'name': grid_file.split('/')[-1].split('.txt')[0]}

def plot_2d_hist(hist):
    # plot the 2D histogram
    import matplotlib.pyplot as plt
    name = hist['name']
    plt.figure(figsize=(10, 6))
    hist_masked = np.ma.masked_where(hist['hist'].T == 0, hist['hist'].T)
    
    plt.imshow(hist_masked, aspect='auto', cmap='viridis')
    plt.xlabel('Energy')
    plt.ylabel('Grad')
    y_ticks = np.arange(0, hist['hist'].shape[1])  # Change step size as needed
    plt.yticks(y_ticks, hist['y'][y_ticks])

    # Set the y-axis labels
    x_ticks = np.arange(0, hist['hist'].shape[0])  # Change step size as needed
    plt.xticks(x_ticks, hist['x'][x_ticks])

    # plt.gca().invert_xaxis()
    plt.gca().invert_yaxis()

    print(f"name: {name} saved to ./graphs/{name}.png")
    plt.savefig(f'./graphs/{name}.png')

def _get_2d_hist(args):
    return get_2d_hist(*args)


if __name__ == "__main__":


    target_name_dicts = pd.read_csv('data/coremof/targets_names_cifs.mix.clean.per_mass.csv')
    grid_dir = "data/coremof_potentials_0.5A_N2"  

    # targets = target_name_dicts['targets']
    
    targets_N2 = target_name_dicts['targets_N2'].values
    targets_CO2 = target_name_dicts['targets_CO2'].values
    targets = np.stack([targets_CO2, targets_N2], axis=1)
    
    names = target_name_dicts['names']

    fnames = [str(fname)+".txt" for fname in names]

    ener_binwid = 2      
    grad_binwid = 25 
    ener_range = [-30,0] 
    grad_range = [0,150]  
    
    with mp.Pool(8) as pool:
        ls_hist_list = list(tqdm(pool.imap(_get_2d_hist, 
                                           [(os.path.join(grid_dir, _grid_file), ener_range, grad_range, ener_binwid, grad_binwid) 
                                            for _grid_file in fnames]), 
                                 total=len(fnames)))

    hists = []
    
    for i in tqdm(range(len(names))):
        hists.append(ls_hist_list[i]['hist'])

    dataset = hist2dDataset(np.array(names), np.array(targets), np.array(hists))
    
    joblib.dump(dataset, "data/iza/2d_hist_dataset.per_mass.pkl")
    