import os
import json


os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "42"

from net import EquiformerV2_OC20
import numpy as np
from pymatgen.core import Structure
from accelerate.utils import tqdm
import torch
from torch import nn
from torch.utils.data import random_split
from torch_geometric.data import Dataset, Data
from torch_geometric.loader import DataLoader
import wandb
from data import MOFDataset
import matplotlib.pyplot as plt
import torch.nn.functional as F
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.metrics import root_mean_squared_error, mean_absolute_percentage_error, mean_absolute_error
from utils import shrink_structure
from data import build_pyg_data_one_site, build_data_list, build_data_list_in_frac
from torch_geometric.data import Data, Batch
import joblib

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from accelerate import Accelerator
accelerator = Accelerator()


def inference_contribution(model, data_list, device, inference_batch=96):

    model.eval()
    
    # Inference in batches
    y_ml_tensor = torch.zeros(len(data_list))
    for start in tqdm(range(0, len(data_list), inference_batch)):
        batch_data = data_list[start:start+inference_batch]
        batch = Batch.from_data_list(batch_data).to(device)
        preds = model(batch).detach().cpu()
        y_ml_tensor[start:start+len(preds)] = preds.view(-1)

    print(y_ml_tensor.shape)
    print(len(data_list))
    pred_adp_flat = y_ml_tensor.detach().numpy()
    
    return pred_adp_flat

qmof_data = pd.read_csv("data/qmof/targets_names_cifs_qmof.all.csv")
qmof_names = qmof_data["names"].values

dataset = joblib.load("data/qmof/dataset_qmof_onehot_r8s4.all.shrink.pkl")
element_list = dataset.element_lists
print("Number of elements:", len(element_list))
inp_features_len = len(element_list)

root_dir = "checkpoints/qmof"
lr = 2e-4
model_kwargs = json.load(open(os.path.join(root_dir, "config.json"), "r"))

seed = 123
torch.manual_seed(1234)

model = EquiformerV2_OC20(**model_kwargs)

# device = "cuda:0"
device = accelerator.device

model.to(device)

optim = torch.optim.Adam(model.parameters(), lr=lr)
optim.zero_grad()

test_size = int(0.15 * len(dataset))
val_size = int(0.15 * len(dataset))
train_size = len(dataset) - val_size - test_size

generator_test = torch.Generator().manual_seed(1234) # FIX SEED
trainval_data, test_dataset = random_split( # FIX
    dataset,
    [train_size+val_size, test_size],
    generator=generator_test,
)

generator_trainval = torch.Generator().manual_seed(seed)
train_dataset, val_dataset = random_split(
    trainval_data,
    [train_size, val_size],
    generator=generator_trainval,
)

test_loader = DataLoader(
    test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False
)

criterion = nn.MSELoss()

model = accelerator.prepare(model)
accelerator.load_state(os.path.join(root_dir))

y_pred = []
y_true = []
model.eval()               
for i, data in enumerate(test_loader):
    cif_name = data.name[0]

    cif_idx = np.where(qmof_names == cif_name)[0][0]
    cif_str = qmof_data.cifs[cif_idx]
    structure = Structure.from_str(cif_str, fmt="cif")
    
    structure = shrink_structure(structure)

    data_list, center_list, site_len = build_data_list_in_frac(
        structure, 2.0, element_list, radius=8, return_site_length=True
    )
    pred_adp_flat = inference_contribution(model, data_list, device, inference_batch=86)
    pred_adp = np.sum(pred_adp_flat) / site_len
    y_pred.append(pred_adp)
    y_true.append(data.y.item())
    print(f"{i+1}/{len(test_loader)}: {cif_name}, Predicted ADP: {pred_adp}, True ADP: {data.y.item()}")
        
y_true = np.array(y_true)
y_pred = np.array(y_pred)

print(y_true.shape)
print(y_pred.shape)


y_true_ = y_true
y_pred_ = y_pred 

y_pred_ = np.where(y_pred_ < 0, 0, y_pred_)


# Assuming y_true_ and y_pred_ are already defined
# MAE = 0.268
MAE = mean_absolute_error(y_true_, y_pred_)
R2 = r2_score(y_true_, y_pred_)
RMSE = root_mean_squared_error(y_true_, y_pred_)

MAPE = mean_absolute_percentage_error(y_true_, y_pred_)

print(R2,RMSE,MAPE)
print("y_true max", np.max(y_true_))


fig, ax = plt.subplots(1, 2, figsize=(13, 6))

n2_limit = max(y_pred_)
mask_n2 = (y_pred_ <= n2_limit) & (y_true_ <= n2_limit) 

y_true_N2 = y_true_[mask_n2]
y_pred_N2 = y_pred_[mask_n2]

extent = [0, n2_limit, 0, n2_limit]

hb1 = ax[0].hexbin(y_true_N2, y_pred_N2, gridsize=30, cmap='Blues', alpha=0.8, bins='log', extent=extent)
ax[0].set_xlabel('y_true')
ax[0].set_ylabel('y_pred')
ax[0].set_title('Hexbin y_true vs y_pred')
ax[0].set_xlim(0, n2_limit)
ax[0].set_ylim(0, n2_limit)
ax[0].plot([0, n2_limit], [0, n2_limit], 'k--', lw=2)
ax[0].text(0.95, 0.05, f'R² = {R2:.3f}\nMAE = {MAE:.3f}\nRMSE = {RMSE:.3f}',
           transform=ax[0].transAxes, ha='right', va='bottom',
           bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))


ax[1].scatter(y_true_, y_pred_, alpha=0.8)
ax[1].set_xlabel('y_true')
ax[1].set_ylabel('y_pred')
ax[1].set_title('Scatter y_true vs y_pred')
# ax[1].set_xlim(0, n2_limit)
# ax[1].set_ylim(0, n2_limit)
ax[1].plot([0, n2_limit], [0, n2_limit], 'k--', lw=2)
ax[1].text(0.95, 0.05, f'R² = {R2:.3f}\nMAE = {MAE:.3f}\nRMSE = {RMSE:.3f}',
           transform=ax[1].transAxes, ha='right', va='bottom',
           bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

plt.tight_layout()
plt.savefig('./figures/qmof_y_true_vs_y_pred.png')
plt.close()

plt.figure(figsize=(6, 6))
hb1 = plt.hexbin(y_true_N2, y_pred_N2, gridsize=30, cmap='Blues', alpha=0.8, bins='log', extent=extent)

# 边框线加粗
ax = plt.gca()
for spine in ax.spines.values():
    spine.set_linewidth(1.8)

# ticks 加长、稍微加粗
ax.tick_params(width=1.8, length=6)


plt.xlim(0, n2_limit)
plt.ylim(0, n2_limit)
plt.plot([0, n2_limit], [0, n2_limit],  color="black", linestyle="-", linewidth=1.5)
plt.tight_layout()
plt.savefig('./figures/qmof_y_true_vs_y_pred.svg')
plt.close()


    
