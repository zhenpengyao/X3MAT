import os
import json
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "42"

import torch
from torch.utils.data import random_split
import numpy as np
from pymatgen.core import Structure
from data import MOFDataset
from net import EquiformerV2_OC20
import joblib
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data, Batch
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.metrics import root_mean_squared_error, mean_absolute_percentage_error, mean_absolute_error

from data import build_pyg_data_one_site, build_data_list, build_data_list_in_frac

import warnings
warnings.filterwarnings("ignore")

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from accelerate import Accelerator

accelerator = Accelerator()

dataset = joblib.load("data/iza/dataset_zeolite_onehot_r5s3.per_vol.pkl")
element_list = dataset.element_lists
print("Number of elements:", len(element_list))
inp_features_len = len(element_list)

root_dir = "checkpoints/zeolite_r5s3/legendary-donkey-15"


model_kwargs = json.loads(open(os.path.join(root_dir, "config.json")).read())

print(model_kwargs["max_neighbors"])

model = EquiformerV2_OC20(**model_kwargs)

device = accelerator.device

model.to(device)
optim = torch.optim.Adam(model.parameters(), lr=1e-6)
optim.zero_grad()


seed = 1234

test_size = int(0.15 * len(dataset))
val_size = int(0.15 * len(dataset))
train_size = len(dataset) - val_size - test_size

generator_test = torch.Generator().manual_seed(1234)  # FIX SEED
trainval_data, test_dataset = random_split(  # FIX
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

print(len(dataset))

test_loader = DataLoader(
    test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True
)

# model, optim, test_loader = accelerator.prepare(model, optim, test_loader)
model = accelerator.prepare(model)
accelerator.load_state(root_dir)

from data import build_pyg_data_one_site
from utils import find_neighbor_atoms, get_element_onehot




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

element_list = ["Si", "O"]


df = pd.read_csv("data/iza/targets_names_cifs.per_vol.csv")
df_names = df["names"].values
df_cif_strs = df["cifs"].values

y_pred = []
y_true = []
for i, data in enumerate(test_loader):
    cif_name = data.name[0]
    cif_idx = np.where(df_names == cif_name)[0][0]
    structure = Structure.from_str(df_cif_strs[cif_idx], fmt="cif")
    data_list, center_list, site_len = build_data_list_in_frac(
        structure, 0.5, element_list, radius=5.0, return_site_length=True
    )
    pred_adp_flat = inference_contribution(model, data_list, device, inference_batch=32)
    pred_adp = np.sum(pred_adp_flat) / site_len
    y_pred.append(pred_adp)
    y_true.append(data.y.item())
    print(f"{i+1}/{len(test_loader)}: {cif_name}, Predicted ADP: {pred_adp}, True ADP: {data.y.item()}")


y_true = np.array(y_true)
y_pred = np.array(y_pred)

print(y_true.shape)
print(y_pred.shape)


import matplotlib.colors as colors


cmap = plt.cm.Blues
cmap_colors = cmap(np.linspace(0, 1, 256))
cmap_colors[0] = [1, 1, 1, 1] 
custom_cmap = colors.ListedColormap(cmap_colors)

y_true_ = y_true
y_pred_ = y_pred

# Calculate metrics
MAE = mean_absolute_error(y_true_, y_pred_)
R2 = r2_score(y_true_, y_pred_)
RMSE = root_mean_squared_error(y_true_, y_pred_)
MAPE = mean_absolute_percentage_error(y_true_, y_pred_)

print("Zeolite test set results:")
print(f"MAE: {MAE:.4f}, R2: {R2:.4f}, RMSE: {RMSE:.4f}, MAPE: {MAPE:.4f}")

n2_limit = max(y_true_)


grid_y = int(30/np.max(y_true_) * np.max(y_pred_)) + 1

fig, ax = plt.subplots(1, 2, figsize=(13, 6))

extent = [0, n2_limit, 0, n2_limit]

plt.figure(figsize=(6.5, 6))
hb1 = plt.hexbin(y_true_, y_pred_, gridsize=grid_y, cmap=custom_cmap, alpha=0.8,  extent=extent, )

plt.xlim(0, n2_limit)
plt.ylim(0, n2_limit)
plt.plot([0, n2_limit], [0, n2_limit], 'k--', lw=2)
plt.tight_layout()
plt.gcf().set_facecolor('white')
plt.savefig('./figures/zeolite_y_true_vs_y_pred.svg')
plt.close()

    

