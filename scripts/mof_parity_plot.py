import os
import json

# ============ SETTINGS FOR REPRODUCIBILITY ============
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

from utils import shrink_structure
from data import  build_data_list_in_frac

import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.metrics import root_mean_squared_error, mean_absolute_percentage_error, mean_absolute_error

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from accelerate import Accelerator

accelerator = Accelerator()

dataset = joblib.load("data/coremof/dataset_mof_onehot_r6s4.per_vol.shrink.pkl")
element_list = dataset.element_lists
print("Number of elements:", len(element_list))

root_dir = "checkpoints/mof_r6s4/rich-haze-17"

model_kwargs = json.loads(open(os.path.join(root_dir, "config.json")).read())

print(model_kwargs["max_neighbors"])

model = EquiformerV2_OC20(**model_kwargs)

device = accelerator.device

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

print(len(dataset))

test_loader = DataLoader(
    test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False
)

model = accelerator.prepare(model)
accelerator.load_state(root_dir)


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

mof_cif_folder = "data/coremof/coremof_source_file"  

y_pred = []
y_true = []
for i, data in enumerate(test_loader):
    cif_name = data.name[0]
    structure = Structure.from_file(os.path.join(mof_cif_folder, cif_name + ".cif"))

    structure = shrink_structure(structure)

    data_list, center_list, site_len = build_data_list_in_frac(
        structure, 1.0, element_list, radius=6.0, return_site_length=True
    )
    pred_adp_flat = inference_contribution(model, data_list, device, inference_batch=16)
    pred_adp = np.sum(pred_adp_flat) / site_len
    y_pred.append(pred_adp)
    y_true.append(data.y.item())
    print(f"{i+1}/{len(test_loader)}: {cif_name}, Predicted ADP: {pred_adp}, True ADP: {data.y.item()}")


y_true = np.array(y_true)
y_pred = np.array(y_pred)

y_true_ = y_true * 1.249 
y_pred_ = y_pred * 1.249 

y_pred_ = np.where(y_pred_ < 0, 0, y_pred_)

MAE = mean_absolute_error(y_true_, y_pred_)
R2 = r2_score(y_true_, y_pred_)
RMSE = root_mean_squared_error(y_true_, y_pred_)
MAPE = mean_absolute_percentage_error(y_true_, y_pred_)

print("MOF test set results:")
print(f"MAE: {MAE}, R2: {R2}, RMSE: {RMSE}, MAPE: {MAPE}")

n2_limit = 720
mask_n2 = (y_pred_ <= n2_limit) & (y_true_ <= n2_limit) 

y_true_N2 = y_true_[mask_n2]
y_pred_N2 = y_pred_[mask_n2]

extent = [0, n2_limit, 0, n2_limit]

plt.figure(figsize=(6.5, 6))
hb1 = plt.hexbin(y_true_N2, y_pred_N2, gridsize=30, cmap='Blues', alpha=0.8, bins='log', extent=extent)

plt.xlim(0, n2_limit)
plt.ylim(0, n2_limit)
plt.plot([0, n2_limit], [0, n2_limit], 'k--', lw=2)
plt.tight_layout()
plt.savefig('./figures/mof_y_true_vs_y_pred.svg')
plt.close()
