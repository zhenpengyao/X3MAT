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
from data import MOFDataset
import random
import swanlab
from torch_geometric.data import Batch  
import joblib
import torch.nn.functional as F
from accelerate import Accelerator

accelerator = Accelerator()

torch.autograd.set_detect_anomaly(True)

dataset = joblib.load("data/coremof/dataset_mix_onehot_r6s4.per_vol.shrink.pkl")
element_list = dataset.element_lists
print("Number of elements:", len(element_list))
inp_features_len = len(element_list)

lr = 8e-04
root_dir = "checkpoints/equifromerv2_mix_cc_r6s4_nonorm/fragrant-frost-2"
model_kwargs = json.loads(open(os.path.join(root_dir, "config.json")).read())

train_batch = 128
test_batch = 128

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
    train_dataset, batch_size=1, shuffle=True, num_workers=0, pin_memory=False
)
test_loader = DataLoader(
    test_dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=False
)

criterion = nn.MSELoss()

model, optim, train_loader = accelerator.prepare(model, optim, train_loader)

project_name = "e3mat_mix_single_gpu"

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
        natoms = batch_lens
        site_len = data.structure_sites_length
        atomic_numbers = torch.argmax(data.x, dim=1)

        # build data_list for saving memory by use train_batch once
        data_list = []
        for i, bcm in enumerate(data.batch_change_mark):
            if i == data.batch_change_mark.shape[0] - 1:
                next_mark = data.x.shape[0]
            else:
                next_mark = data.batch_change_mark[i+1]
            d = Data(
                x=data.x[data.batch_change_mark[i]:next_mark],
                batch=torch.zeros_like(data.x[data.batch_change_mark[i]:next_mark]).long().to(device),
                atomic_numbers=atomic_numbers[data.batch_change_mark[i]:next_mark],
                natoms=natoms[i],
                pos=data.pos[data.batch_change_mark[i]:next_mark],
            )
            data_list.append(d)


        y_ml_tensor = torch.zeros(len(data_list), 2).to(device)
        for start in range(0, len(data_list), train_batch):
            batch_data = data_list[start:start+train_batch]
            batch = Batch.from_data_list(batch_data).to(device)
            preds = model(batch)
            y_ml_tensor[start:start+len(preds),:] = preds
            
        y = data.y

        y_ml = torch.sum(y_ml_tensor, dim=0) / site_len


        loss = criterion(y_ml, y)
        loss_tot += loss.item()
        accelerator.backward(loss)
        

        optim.step()
        optim.zero_grad()

    with torch.no_grad():
        model.eval()
        for step, data in enumerate(test_loader):
            data = data.to(device)
            data.batch = data.batch_
            batch_lens = data.batch_change_mark[1:] -  data.batch_change_mark[:-1]
            batch_lens = torch.cat([batch_lens, torch.tensor([data.x.shape[0] - data.batch_change_mark[-1]]).to(device)])
            natoms = batch_lens
            site_len = data.structure_sites_length
            atomic_numbers = torch.argmax(data.x, dim=1)

            data_list = []
            for i, bcm in enumerate(data.batch_change_mark):
                if i == data.batch_change_mark.shape[0] - 1:
                    next_mark = data.x.shape[0]
                else:
                    next_mark = data.batch_change_mark[i+1]
                d = Data(
                    x=data.x[data.batch_change_mark[i]:next_mark],
                    batch=torch.zeros_like(data.x[data.batch_change_mark[i]:next_mark]).long().to(device),
                    atomic_numbers=atomic_numbers[data.batch_change_mark[i]:next_mark],
                    natoms=natoms[i],
                    pos=data.pos[data.batch_change_mark[i]:next_mark],
                )
                data_list.append(d)
            

            y_ml_tensor = torch.zeros(len(data_list),2)
            for start in range(0, len(data_list), test_batch):
                batch_data = data_list[start:start+test_batch]
                batch = Batch.from_data_list(batch_data).to(device)
                preds = model(batch).detach().cpu()
                y_ml_tensor[start:start+len(preds), :] = preds
            
            y = data.y.cpu()

            y_ml = torch.sum(y_ml_tensor, dim=0) / site_len.cpu()
            

            err = criterion(y_ml, y)

            test_loss_tot += err.item()
            test_mae_tot += F.l1_loss(y_ml, y).item()
            test_N2_mae += F.l1_loss(y_ml[1], y[1]).item()
            test_CO2_mae += F.l1_loss(y_ml[0], y[0]).item()

            selecetivity_ml = y_ml[0] / (y_ml[1] + 1)
            selecetivity = y[0] / (y[1] + 1)
            
            if torch.isnan(selecetivity_ml).any() or torch.isinf(selecetivity_ml).any() or torch.isnan(selecetivity).any() or torch.isinf(selecetivity).any():
                pass
            else:
                test_se.append(torch.abs(selecetivity_ml - selecetivity).item())
            

    test_mae_loss = test_mae_tot / test_size
    test_N2_mae_loss = test_N2_mae / test_size
    test_CO2_mae_loss = test_CO2_mae / test_size
    test_se_tot = torch.tensor(test_se).mean()

    if accelerator.is_main_process:
        if test_mae_loss < best_mae_loss:
            best_mae_loss = test_mae_loss
            checkpoint_dir_best = os.path.join(checkpoint_dir, f"checkpoint_best")
            accelerator.save_state(checkpoint_dir_best)
    
        if epoch % 10 == 0:
            checkpoint_dir_epoch = os.path.join(checkpoint_dir, f"checkpoint_{epoch}")
            accelerator.save_state(checkpoint_dir_epoch)

        swanlab.log(
            {
                "Epoch": epoch,
                "Train_Loss": float(loss_tot) / train_size,
                "Test_Loss": float(test_loss_tot) / test_size,
                "Test_MAE_Loss": test_mae_loss,
                "Test_Selectivity_MAE": test_se_tot,
                "Test_N2_MAE": test_N2_mae_loss,
                "Test_CO2_MAE": test_CO2_mae_loss,
                
            }
        )

        accelerator.print(
            {
                "Epoch": epoch,
                "Train_Loss": float(loss_tot) / train_size,
                "Test_Loss": float(test_loss_tot) / test_size,
                "Test_MAE_Loss": test_mae_loss,
                "Test_Selectivity_MAE": test_se_tot,
                "Test_N2_MAE": test_N2_mae_loss,
                "Test_CO2_MAE": test_CO2_mae_loss,
            }
        )
    

if accelerator.is_main_process:
    with open("best.txt", "w") as f:
        f.write(str(best_mae_loss))
        