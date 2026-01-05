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
import random
import swanlab
import joblib

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from accelerate import Accelerator

accelerator = Accelerator()

dataset = joblib.load("data/coremof/dataset_mof_onehot_r6s4.per_vol.shrink.pkl")
element_list = dataset.element_lists
print("Number of elements:", len(element_list))
inp_features_len = len(element_list)

lr = 8e-04
root_dir = "checkpoints/mof_r6s4/rich-haze-17"
model_kwargs = json.loads(open(os.path.join(root_dir, "config.json")).read())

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
    train_dataset, batch_size=1, shuffle=True, num_workers=0, pin_memory=False
)
test_loader = DataLoader(
    test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False
)
val_loader = DataLoader(
    val_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False
)


criterion = nn.MSELoss()

model, optim, train_loader = accelerator.prepare(model, optim, train_loader)

project_name = "e3mat_mof"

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
        y_ml = torch.sum(yml_tensor) / site_len
    

        loss = criterion(y_ml.squeeze(), y.squeeze())
        loss_tot += loss.item()
        # loss.backward()
        accelerator.backward(loss)

        optim.step()
        optim.zero_grad()

    model.eval()
    with torch.no_grad():
        val_mae_tot = 0.0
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

            y_ml = torch.sum(yml_tensor) / site_len

            val_mae_tot += torch.abs(y_ml.squeeze() - y.squeeze()).item()

    val_mae_loss = val_mae_tot / val_size

    if val_mae_loss < best_mae_loss:
        best_mae_loss = val_mae_loss
        accelerator.save_state(checkpoint_dir)

    if epoch % 10 == 0:
        checkpoint_dir_epoch = os.path.join(checkpoint_dir, f"checkpoint_{epoch}")
        accelerator.save_state(checkpoint_dir_epoch)
                
    if accelerator.is_main_process:

        swanlab.log(
            {
                "Epoch": epoch,
                "Train_Loss": float(loss_tot) / train_size,
                "Val_MAE_Loss": val_mae_loss,
            }
        )
        accelerator.print(
            {
                "Epoch": epoch,
                "Train_Loss": float(loss_tot) / train_size,
                "Val_MAE_Loss": val_mae_loss,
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
accelerator.load_state(checkpoint_dir)
accelerator.wait_for_everyone()

# Run test evaluation
test_loss_tot = 0.0
test_mae_tot = 0.0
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

        y_ml = torch.sum(yml_tensor) / site_len

        err = criterion(y_ml.squeeze(), y.squeeze())

        test_loss_tot += err.item()
        test_mae_tot += torch.abs(y_ml.squeeze() - y.squeeze()).item()
        
        test_predictions.append(y_ml.item())
        test_targets.append(y.item())

test_mae_loss = test_mae_tot / test_size
test_mse_loss = test_loss_tot / test_size

if accelerator.is_main_process:
    accelerator.print("\n" + "="*60)
    accelerator.print("Test Results:")
    accelerator.print(f"  Test MSE Loss: {test_mse_loss:.6f}")
    accelerator.print(f"  Test MAE Loss: {test_mae_loss:.6f}")
    accelerator.print("="*60 + "\n")
    
    swanlab.log({
        "Test_MSE_Loss": test_mse_loss,
        "Test_MAE_Loss": test_mae_loss,
        "Final_Best_Val_MAE": best_mae_loss,
    })



# write the best_mae_loss and test results to best.txt
if accelerator.is_main_process:
    with open(os.path.join(checkpoint_dir, "best.txt"), "w") as f:
        f.write(f"Best Val MAE: {best_mae_loss}\n")
        f.write(f"Test MSE Loss: {test_mse_loss}\n")
        f.write(f"Test MAE Loss: {test_mae_loss}\n")
    swanlab.finish()
        
    
