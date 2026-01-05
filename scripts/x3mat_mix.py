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
import swanlab
from data import MOFDataset
import torch.nn.functional as F
import joblib

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from accelerate import Accelerator

accelerator = Accelerator()

dataset = joblib.load("data/coremof/dataset_mix_onehot_r6s4.per_vol.shrink.pkl")
element_list = dataset.element_lists
print("Number of elements:", len(element_list))
inp_features_len = len(element_list)
print(dataset[0].y.shape)

lr = 5e-04
root_dir = "checkpoints/mix_r6s4/fragrant-frost-2"
model_kwargs = json.load(open(os.path.join(root_dir, "config.json"), "r"))

model = EquiformerV2_OC20(**model_kwargs)

device = accelerator.device

model.to(device)
optim = torch.optim.Adam(model.parameters(), lr=lr)
optim.zero_grad()

seed = 1234
torch.manual_seed(seed)

test_size = int(0.15 * len(dataset))
val_size = int(0.15 * len(dataset))
train_size = len(dataset) - val_size - test_size

generator_test = torch.Generator().manual_seed(1234)  # FIX SEED for test split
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
    train_dataset, batch_size=1, shuffle=True, num_workers=0, pin_memory=True
)
test_loader = DataLoader(
    test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True
)
val_loader = DataLoader(
    val_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True
)

criterion = nn.MSELoss()

model, optim, train_loader = accelerator.prepare(model, optim, train_loader)


project_name = "e3mat_mix"


run_name = None
if accelerator.is_main_process:
    run = swanlab.init(
        project=project_name,
        reinit=True,
        config=model_kwargs,
        anonymous="must",
    )
    
    print(run.public.json())
    run_name = run.public.cloud.experiment_name

accelerator.wait_for_everyone()
checkpoint_dir = f"checkpoints/{project_name}/{run_name}"


if accelerator.is_main_process:
    print(checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    with open(os.path.join(checkpoint_dir, "config.json"), "w") as f:
        json.dump(model_kwargs, f, indent=4)

best_mae_loss = float('inf')

num_epochs = 100
for epoch in range(0, num_epochs):
    loss_tot = 0.0
    test_loss_tot = 0.0
    test_mae_tot = 0.0
    test_se = []
    test_N2_mae = 0.0
    test_CO2_mae = 0.0
    model.train()
    for step, data in enumerate(tqdm(train_loader)):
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

        # since I set the site with atoms amount < 3 to 0, the true site number should be recalculated
        y_ml = torch.sum(yml_tensor, dim=0) / site_len

        if torch.isnan(y_ml).any() or torch.isinf(y_ml).any():
            if epoch == 0:
                with open("error_mof_names_mix_r6s38.txt", "a") as f:
                    f.write(f"{data.name}\n")
            continue
        

        loss = criterion(y_ml, y)
        loss_tot += loss.item()
        accelerator.backward(loss)

        optim.step()
        optim.zero_grad()

    model.eval()
    with torch.no_grad():
        val_mae_tot = 0.0
        val_N2_mae = 0.0
        val_CO2_mae = 0.0
        val_se = []
        for step, data in enumerate(tqdm(val_loader)):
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
            
            val_mae_tot += F.l1_loss(y_ml, y).item()
            val_N2_mae += F.l1_loss(y_ml[1], y[1]).item()
            val_CO2_mae += F.l1_loss(y_ml[0], y[0]).item()
            
            selecetivity_ml = y_ml[0] / (y_ml[1] + 1)
            selecetivity = y[0] / (y[1] + 1)
            if not (torch.isnan(selecetivity_ml).any() or torch.isinf(selecetivity_ml).any() or torch.isnan(selecetivity).any() or torch.isinf(selecetivity).any()):
                val_se.append(torch.abs(selecetivity_ml - selecetivity).item())

    val_mae_loss = val_mae_tot / val_size
    val_N2_mae_loss = val_N2_mae / val_size
    val_CO2_mae_loss = val_CO2_mae / val_size
    val_se_tot = torch.tensor(val_se).mean() if val_se else 0.0

    if val_mae_loss < best_mae_loss:
        best_mae_loss = val_mae_loss
        checkpoint_dir_best = os.path.join(checkpoint_dir, f"checkpoint_best")
        accelerator.save_state(checkpoint_dir_best)

    if epoch % 10 == 0:
        checkpoint_dir_epoch = os.path.join(checkpoint_dir, f"checkpoint_{epoch}")
        accelerator.save_state(checkpoint_dir_epoch)

    if accelerator.is_main_process:
        swanlab.log(
            {
                "Epoch": epoch,
                "Train_Loss": float(loss_tot) / train_size,
                "Val_MAE_Loss": val_mae_loss,
                "Val_Selectivity_MAE": val_se_tot,
                "Val_N2_MAE": val_N2_mae_loss,
                "Val_CO2_MAE": val_CO2_mae_loss,
            }
        )

        accelerator.print(
            {
                "Epoch": epoch,
                "Train_Loss": float(loss_tot) / train_size,
                "Val_MAE_Loss": val_mae_loss,
                "Val_Selectivity_MAE": val_se_tot,
                "Val_N2_MAE": val_N2_mae_loss,
                "Val_CO2_MAE": val_CO2_mae_loss,
            }
        )

# ============ Training finished, now run test on best checkpoint ============
if accelerator.is_main_process:
    accelerator.print("\n" + "="*60)
    accelerator.print("Training finished! Loading best checkpoint for testing...")
    accelerator.print(f"Best validation MAE: {best_mae_loss:.6f}")
    accelerator.print("="*60 + "\n")

# Load the best checkpoint
accelerator.wait_for_everyone()
checkpoint_dir_best = os.path.join(checkpoint_dir, f"checkpoint_best")
accelerator.load_state(checkpoint_dir_best)
accelerator.wait_for_everyone()

# Run test evaluation
test_loss_tot = 0.0
test_mae_tot = 0.0
test_N2_mae = 0.0
test_CO2_mae = 0.0
test_se = []
test_predictions = []
test_targets = []

model.eval()
with torch.no_grad():
    for step, data in enumerate(tqdm(test_loader, desc="Testing")):
        data = data.to(device)
        data.batch = data.batch_
        batch_lens = data.batch_change_mark[1:] - data.batch_change_mark[:-1]
        batch_lens = torch.cat([batch_lens, torch.tensor([data.x.shape[0] - data.batch_change_mark[-1]]).to(device)])
        data.natoms = batch_lens
        
        site_len = data.structure_sites_length
        total_batch = data.batch[-1] + 1
        data.atomic_numbers = torch.argmax(data.x, dim=1)

        y = data.y
        yml_tensor = model(data)

        y_ml = torch.sum(yml_tensor, dim=0) / site_len
        
        err = criterion(y_ml, y)

        test_loss_tot += err.item()
        test_mae_tot += F.l1_loss(y_ml, y).item()
        test_N2_mae += F.l1_loss(y_ml[1], y[1]).item()
        test_CO2_mae += F.l1_loss(y_ml[0], y[0]).item()
        
        selecetivity_ml = y_ml[0] / (y_ml[1] + 1)
        selecetivity = y[0] / (y[1] + 1)
        if not (torch.isnan(selecetivity_ml).any() or torch.isinf(selecetivity_ml).any() or torch.isnan(selecetivity).any() or torch.isinf(selecetivity).any()):
            test_se.append(torch.abs(selecetivity_ml - selecetivity).item())
        
        test_predictions.append(y_ml.cpu().numpy())
        test_targets.append(y.cpu().numpy())

test_mae_loss = test_mae_tot / test_size
test_mse_loss = test_loss_tot / test_size
test_N2_mae_loss = test_N2_mae / test_size
test_CO2_mae_loss = test_CO2_mae / test_size
test_se_tot = torch.tensor(test_se).mean() if test_se else 0.0

if accelerator.is_main_process:
    accelerator.print("\n" + "="*60)
    accelerator.print("Test Results:")
    accelerator.print(f"  Test MSE Loss: {test_mse_loss:.6f}")
    accelerator.print(f"  Test MAE Loss: {test_mae_loss:.6f}")
    accelerator.print(f"  Test N2 MAE: {test_N2_mae_loss:.6f}")
    accelerator.print(f"  Test CO2 MAE: {test_CO2_mae_loss:.6f}")
    accelerator.print(f"  Test Selectivity MAE: {test_se_tot:.6f}")
    accelerator.print("="*60 + "\n")
    
    swanlab.log({
        "Test_MSE_Loss": test_mse_loss,
        "Test_MAE_Loss": test_mae_loss,
        "Test_N2_MAE": test_N2_mae_loss,
        "Test_CO2_MAE": test_CO2_mae_loss,
        "Test_Selectivity_MAE": test_se_tot,
        "Final_Best_Val_MAE": best_mae_loss,
    })
    

# write the best_mae_loss and test results to best.txt
if accelerator.is_main_process:
    with open(os.path.join(checkpoint_dir, "best.txt"), "w") as f:
        f.write(f"Best Val MAE: {best_mae_loss}\n")
        f.write(f"Test MSE Loss: {test_mse_loss}\n")
        f.write(f"Test MAE Loss: {test_mae_loss}\n")
        f.write(f"Test N2 MAE: {test_N2_mae_loss}\n")
        f.write(f"Test CO2 MAE: {test_CO2_mae_loss}\n")
        f.write(f"Test Selectivity MAE: {test_se_tot}\n")
    swanlab.finish()

    