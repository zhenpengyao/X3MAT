import os
import json

# ============ SETTINGS FOR REPRODUCIBILITY ============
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
from data import MOFDataset
import matplotlib.pyplot as plt
import torch.nn.functional as F
import joblib
from sklearn.metrics import r2_score
from sklearn.metrics import root_mean_squared_error, mean_absolute_percentage_error, mean_absolute_error

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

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

seed = 1234
torch.manual_seed(seed)

test_size = int(0.15 * len(dataset))
val_size = int(0.15 * len(dataset))
train_size = len(dataset) - val_size - test_size

generator_test = torch.Generator().manual_seed(1234)  # FIX SEED
trainval_data, test_dataset = random_split(
    dataset,
    [train_size + val_size, test_size],
    generator=generator_test,
)

generator_trainval = torch.Generator().manual_seed(seed)
train_dataset, val_dataset = random_split(
    trainval_data,
    [train_size, val_size],
    generator=generator_trainval,
)


train_loader = DataLoader(
    train_dataset, batch_size=1, shuffle=True, num_workers=0, pin_memory=False
)
test_loader = DataLoader(
    test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False
)

criterion = nn.MSELoss()

model, train_loader = accelerator.prepare(model, train_loader)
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

# Calculate metrics for CO2
MAE_CO2 = mean_absolute_error(y_true_[:, 0], y_pred_[:, 0])
R2_CO2 = r2_score(y_true_[:, 0], y_pred_[:, 0])
RMSE_CO2 = root_mean_squared_error(y_true_[:, 0], y_pred_[:, 0])
MAPE_CO2 = mean_absolute_percentage_error(y_true_[:, 0], y_pred_[:, 0])

# Calculate metrics for N2
MAE_N2 = mean_absolute_error(y_true_[:, 1], y_pred_[:, 1])
R2_N2 = r2_score(y_true_[:, 1], y_pred_[:, 1])
RMSE_N2 = root_mean_squared_error(y_true_[:, 1], y_pred_[:, 1])
MAPE_N2 = mean_absolute_percentage_error(y_true_[:, 1], y_pred_[:, 1])

# Calculate overall metrics
MAE_overall = mean_absolute_error(y_true_.flatten(), y_pred_.flatten())
R2_overall = r2_score(y_true_.flatten(), y_pred_.flatten())
RMSE_overall = root_mean_squared_error(y_true_.flatten(), y_pred_.flatten())
MAPE_overall = mean_absolute_percentage_error(y_true_.flatten(), y_pred_.flatten())

print("Mix test set results:")
print(f"CO2 - MAE: {MAE_CO2}, R2: {R2_CO2}, RMSE: {RMSE_CO2}, MAPE: {MAPE_CO2}")
print(f"N2  - MAE: {MAE_N2}, R2: {R2_N2}, RMSE: {RMSE_N2}, MAPE: {MAPE_N2}")
print(f"Overall - MAE: {MAE_overall}, R2: {R2_overall}, RMSE: {RMSE_overall}, MAPE: {MAPE_overall}")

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
