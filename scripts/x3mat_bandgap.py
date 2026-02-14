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
from utils import find_neighbor_atoms, get_element_onehot, get_rattle_points, shrink_structure

import wandb
from data import MOFDataset
import random

import joblib

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from accelerate import Accelerator
accelerator = Accelerator()

dataset = joblib.load("datasets/dataset_qmof_onehot_r8s4.all.shrink.pkl")

# Prepare structures from CIF for faster warmup (if method exists)
WARMUP_EPOCHS = 100 # 0 for test
if WARMUP_EPOCHS > 0 and hasattr(dataset, 'prepare_structures'):
    dataset.prepare_structures()

element_list = dataset.element_lists
print("Number of elements:", len(element_list))

inp_features_len = len(element_list)


DEFAULT_RATTLE_GAP = 4.0

RATTLE_RADIUS = float(getattr(dataset, "radius", 8.0))
_gap_attr = getattr(dataset, "gap", None) or getattr(dataset, "step_size", None)
RATTLE_GAP = float(_gap_attr) if _gap_attr is not None else DEFAULT_RATTLE_GAP


def _structure_from_cif(cif_text: str) -> Structure:
    structure = Structure.from_str(cif_text, fmt="cif")
    return shrink_structure(structure)

def _build_rattle_data_from_structure(structure: Structure, target, name=None, cif_text=None):
    """Build rattle data directly from a pre-shrunk Structure (faster warmup)."""
    points = get_rattle_points(structure, DEFAULT_RATTLE_GAP, amplitude=RATTLE_RADIUS)
    neighbors_coords, neighbors_elements = find_neighbor_atoms(
        structure, points, RATTLE_RADIUS
    )

    total_points = len(points)
    x_list = []
    pos_list = []
    batch_list = []
    batch_idx = 0

    for coords, elements in zip(neighbors_coords, neighbors_elements):
        if len(elements) < 2:
            continue
        positions = np.asarray(coords, dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 3:
            continue
        for el in elements:
            if el not in element_list:
                raise ValueError(f"Element {el} not in element list.")
            x_list.append(get_element_onehot(el, element_list))
        pos_list.append(positions)
        batch_list.extend([batch_idx] * len(elements))
        batch_idx += 1

    if not x_list:
        raise ValueError("No valid sites generated from structure.")

    x_tensor = torch.tensor(np.array(x_list, dtype=np.float32), dtype=torch.float32)
    pos_tensor = torch.tensor(np.concatenate(pos_list, axis=0), dtype=torch.float32)
    batch_tensor = torch.tensor(batch_list, dtype=torch.long)
    change_marks = torch.nonzero(
        batch_tensor[1:] != batch_tensor[:-1], as_tuple=False
    ).view(-1) + 1
    batch_change_mark = torch.cat(
        [torch.tensor([0], dtype=torch.long), change_marks]
    )

    data = Data(
        x=x_tensor,
        pos=pos_tensor,
        y=target,
        batch=batch_tensor,
        batch_=batch_tensor.clone(),
        structure_sites_length=int(total_points),
        batch_change_mark=batch_change_mark,
    )
    if name is not None:
        data.name = name
    if cif_text is not None:
        data.cif = cif_text
    return data

def _build_rattle_data(cif_text, target, name=None):
    structure = _structure_from_cif(cif_text)
    points = get_rattle_points(structure, DEFAULT_RATTLE_GAP, amplitude=RATTLE_RADIUS)
    neighbors_coords, neighbors_elements = find_neighbor_atoms(
        structure, points, RATTLE_RADIUS
    )

    total_points = len(points)
    x_list = []
    pos_list = []
    batch_list = []
    batch_idx = 0

    for coords, elements in zip(neighbors_coords, neighbors_elements):
        if len(elements) < 2:
            continue
        positions = np.asarray(coords, dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 3:
            continue
        for el in elements:
            if el not in element_list:
                raise ValueError(f"Element {el} not in element list.")
            x_list.append(get_element_onehot(el, element_list))
        pos_list.append(positions)
        batch_list.extend([batch_idx] * len(elements))
        batch_idx += 1

    if not x_list:
        raise ValueError("No valid sites generated from CIF.")

    x_tensor = torch.tensor(np.array(x_list, dtype=np.float32), dtype=torch.float32)
    pos_tensor = torch.tensor(np.concatenate(pos_list, axis=0), dtype=torch.float32)
    batch_tensor = torch.tensor(batch_list, dtype=torch.long)
    change_marks = torch.nonzero(
        batch_tensor[1:] != batch_tensor[:-1], as_tuple=False
    ).view(-1) + 1
    batch_change_mark = torch.cat(
        [torch.tensor([0], dtype=torch.long), change_marks]
    )

    data = Data(
        x=x_tensor,
        pos=pos_tensor,
        y=target,
        batch=batch_tensor,
        batch_=batch_tensor.clone(),
        structure_sites_length=int(total_points),
        batch_change_mark=batch_change_mark,
    )
    if name is not None:
        data.name = name
    data.cif = cif_text
    return data

def _maybe_rattle_batch(data, dataset=None):
    # Prefer pre-parsed structure for faster warmup (lookup by name)
    name = getattr(data, "name", None)
    if name is not None:
        # Handle DataLoader collate wrapping name in list
        if isinstance(name, (list, tuple)):
            name = name[0]
    
    structure = None
    if dataset is not None and name is not None and hasattr(dataset, "get_structure_by_name"):
        structure = dataset.get_structure_by_name(name)

    # for test
    # assert structure is not None
    if structure is not None:
        return _build_rattle_data_from_structure(
            structure,
            data.y,
            name=name,
            cif_text=data.cif[0] if hasattr(data, "cif") else None
        )
    # Fallback to CIF parsing
    return _build_rattle_data(data.cif[0], data.y, name=name)

        

lr = 5e-04
root_dir = "checkpoints/equifromerv2_qmof_r8s4_all/fearless-cherry-25"

model_kwargs = json.loads(open(os.path.join(root_dir, "config.json")).read())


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

# train_size = 5000
# unused_train_size =  len(trainval_data) - 5000
# val_size = unused_train_size
# train_dataset, val_dataset= random_split(
#     trainval_data, [train_size, unused_train_size]
# )

# Calculate min and max values for target normalization
all_targets = []
for idx in train_dataset.indices:  # Only normalize based on training data
    data = train_dataset.dataset[idx]
    all_targets.append(data.y.item())

y_min = min(all_targets)
y_max = max(all_targets)

print(y_min, y_max)

# Create normalization and denormalization functions
def normalize_target(y):
    return (y - y_min) / (y_max - y_min)

def denormalize_target(y_norm):
    return y_norm * (y_max - y_min) + y_min

    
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

# # RESUME TRAINING FROM CHECKPOINT
accelerator.load_state(root_dir, strict=False)
optim = torch.optim.Adam(model.parameters(), lr=2e-4)
optim.zero_grad()

# exit(0)

project_name = "equifromerv2_qmof_r8s4_all"

run_name = None
if accelerator.is_main_process:
    wandb.init(
        project=project_name,
        reinit=True,
        config=model_kwargs,
        anonymous="must",
        # name="5000"
    )
    wandb.watch(model)

    run_name = wandb.run.name   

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
    val_mae_tot = 0.0
    model.train()
    regenerate = epoch < WARMUP_EPOCHS
    for step, data in enumerate(tqdm(train_loader)):
        if regenerate:
            data = _maybe_rattle_batch(data)
        data = data.to(device)
        data.batch = data.batch_
        batch_lens = data.batch_change_mark[1:] -  data.batch_change_mark[:-1]
        batch_lens = torch.cat([batch_lens, torch.tensor([data.x.shape[0] - data.batch_change_mark[-1]]).to(device)])
        data.natoms = batch_lens
        
        site_len = data.structure_sites_length
        total_batch = data.batch[-1] + 1
        data.atomic_numbers = torch.argmax(data.x, dim=1)

        # y = normalize_target(data.y)
        y = data.y
        
        yml_tensor = model(data)

        # since I set the site with atoms amount < 3 to 0, the true site number should be recalculated
        y_ml = torch.sum(yml_tensor) / site_len

        loss = criterion(y_ml, y[0])
        loss_tot += loss.item()
        # loss.backward()
        accelerator.backward(loss)

        # if step % 128 == 0:
        #     max_norm = 1.0
        #     torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optim.step()
        optim.zero_grad()
    
    model.eval()
    with torch.no_grad():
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

            # since I set the site with atoms amount < 3 to 0, the true site number should be recalculated
            y_ml = torch.sum(yml_tensor) / site_len

            # y_ml = denormalize_target(y_ml)

            err = criterion(y_ml, y[0])

            val_mae_tot += torch.abs(y_ml - y[0]).item()

    val_mae_loss = val_mae_tot / val_size

    if val_mae_loss < best_mae_loss:
        best_mae_loss = val_mae_loss
        accelerator.save_state(checkpoint_dir)
        # accelerator.wait_for_everyone()
        # unwrapped_model = accelerator.unwrap_model(model)
        # accelerator.save(unwrapped_model.state_dict(),  os.path.join(checkpoint_dir, f"checkpoint_best_model.pt"))

    if epoch % 10 == 0:
        checkpoint_dir_epoch = os.path.join(checkpoint_dir, f"checkpoint_{epoch}")
        accelerator.save_state(checkpoint_dir_epoch)
    if accelerator.is_main_process:
        wandb.log(
            {
                "Epoch": epoch,
                "Train_Loss": float(loss_tot) / train_size,
                "Val_MAE_loss" : val_mae_loss,
            }
        )
        accelerator.print(
            {
                "Epoch": epoch,
                "Train_Loss": float(loss_tot) / train_size,
                "Val_MAE_loss" : val_mae_loss,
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
test_names = []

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

        # since I set the site with atoms amount < 3 to 0, the true site number should be recalculated
        y_ml = torch.sum(yml_tensor) / site_len

        # y_ml = denormalize_target(y_ml)
        
        err = criterion(y_ml, y[0])

        test_loss_tot += err.item()
        test_mae_tot += torch.abs(y_ml - y[0]).item()
        
        # Store predictions for analysis
        test_predictions.append(y_ml.item())
        test_targets.append(y[0].item())
        if hasattr(data, 'name'):
            test_names.append(data.name)

test_mae_loss = test_mae_tot / test_size
test_mse_loss = test_loss_tot / test_size

if accelerator.is_main_process:
    accelerator.print("\n" + "="*60)
    accelerator.print("Test Results:")
    accelerator.print(f"  Test MSE Loss: {test_mse_loss:.6f}")
    accelerator.print(f"  Test MAE Loss: {test_mae_loss:.6f}")
    accelerator.print("="*60 + "\n")
    
    # Log test results to wandb
    wandb.log({
        "Test_MSE_Loss": test_mse_loss,
        "Test_MAE_Loss": test_mae_loss,
        "Final_Best_Val_MAE": best_mae_loss,
    })
    
# write the best_mae_loss and test results to best.txt
if accelerator.is_main_process:
    wandb.finish()
    
