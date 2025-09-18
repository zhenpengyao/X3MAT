from equiformer_v2 import EquiformerV2_OC20
import numpy as np
from pymatgen.core import Structure
from accelerate.utils import tqdm
import torch
from torch import nn
from torch.utils.data import random_split
from torch_geometric.data import Dataset, Data
from torch_geometric.loader import DataLoader
import os
import json
import wandb
from data import MOFDataset
import matplotlib.pyplot as plt
import torch.nn.functional as F
import joblib


from accelerate import Accelerator
accelerator = Accelerator()

dataset = joblib.load("data/coremof/dataset_mix_onehot_r6s4.per_vol.shrink.pkl")
element_list = dataset.element_lists
print("Number of elements:", len(element_list))
inp_features_len = len(element_list)

root_dir = "checkpoints/mix_r6s4/fragrant-frost-2"
lr = 5e-04
model_kwargs = json.load(open(os.path.join(root_dir, "config.json"), "r"))

model = EquiformerV2_OC20(**model_kwargs)

device = accelerator.device

model.to(device)
optim = torch.optim.Adam(model.parameters(), lr=lr)
optim.zero_grad()

torch.manual_seed(42)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = random_split(
    dataset, [train_size, test_size]
)


train_loader = DataLoader(
    train_dataset, batch_size=1, shuffle=True, num_workers=0, pin_memory=True
)
test_loader = DataLoader(
    test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True
)

criterion = nn.MSELoss()

model, optim, train_loader = accelerator.prepare(model, optim, train_loader)
accelerator.load_state(os.path.join(root_dir, "checkpoint_best"))

y_pred = []
y_true = []

model.eval()
with torch.no_grad():
    for step, data in enumerate(test_loader):
        data = data.to(device)
        data.batch = data.batch_
        batch_lens = data.batch_change_mark[1:] -  data.batch_change_mark[:-1]
        batch_lens = torch.cat([batch_lens, torch.tensor([data.x.shape[0] - data.batch_change_mark[-1]]).to(device)])
        data.natoms = batch_lens
        
        site_len = data.structure_sites_length
        total_batch = data.batch[-1] + 1
        data.atomic_numbers = torch.argmax(data.x, dim=1)

        y = data.y
        yml_tensor = model(data)
        
        y_ml = torch.sum(yml_tensor, dim=0) / site_len

        err = criterion(y_ml, y)

        y_pred.append(y_ml.cpu().numpy())
        y_true.append(y.cpu().numpy())
    
y_true = np.stack(y_true)
y_pred = np.stack(y_pred)

print(y_true.shape)
print(y_pred.shape)

y_true_ = y_true
y_pred_ = y_pred

y_pred_ = np.where(y_pred_ < 0, 0, y_pred_)

co2_limit = 600
mask_co2 = (y_pred_[:, 0] <= co2_limit) & (y_true_[:, 0] <= co2_limit) 

y_true_CO2 = y_true_[mask_co2, 0]
y_pred_CO2 = y_pred_[mask_co2, 0]

n2_limit = max(y_pred_[:, 1])
mask_n2 = (y_pred_[:, 1] <= n2_limit) & (y_true_[:, 1] <= n2_limit) 

y_true_N2 = y_true_[mask_n2, 1]
y_pred_N2 = y_pred_[mask_n2, 1]

extent_co2 = [0, co2_limit, 0, co2_limit]
extent_n2 = [0, n2_limit, 0, n2_limit]

plt.figure(figsize=(6.5, 6))
hb1 = plt.hexbin(y_true_CO2, y_pred_CO2, gridsize=30, cmap='Blues', alpha=0.8, bins='log', extent=extent_co2)

plt.xlim(0, co2_limit)
plt.ylim(0, co2_limit)
plt.plot([0, co2_limit], [0, co2_limit], 'k--', lw=2)
plt.tight_layout()
plt.savefig('./figures/mix_y_true_vs_y_pred_CO2.svg')
plt.close()


plt.figure(figsize=(6.5, 6))
hb1 = plt.hexbin(y_true_N2, y_pred_N2, gridsize=30, cmap='Blues', alpha=0.8, bins='log', extent=extent_n2)

plt.xlim(0, n2_limit)
plt.ylim(0, n2_limit)
plt.plot([0, n2_limit], [0, n2_limit], 'k--', lw=2)
plt.tight_layout()
plt.savefig('./figures/mix_y_true_vs_y_pred_N2.svg')
plt.close()
