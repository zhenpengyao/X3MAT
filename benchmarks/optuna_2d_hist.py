from __future__ import annotations

import os
import random
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import random_split
from torch import nn
import optuna
import torch.nn.functional as F

from process_2d_hist import (
    hist2dDataset,
    fourLayerMLPModel,
    CNNModel,
    get_2d_hist,
)

# seed everything for reproducibility
random.seed(1234)
np.random.seed(1234)
torch.manual_seed(1234)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# TARGETS_CSV = "data/coremof/targets_names_cifs.mix.clean.per_vol.csv"
# GRID_DIR = "/data/datasets/coremof_potentials_0.5A_N2/"
# 
TARGETS_CSV = "data/iza/targets_names_cifs.per_vol.csv"
GRID_DIR = "/data/datasets/iza_potential_0.5A_N2/" 

# TARGETS_CSV = "data/coremof/targets_names_cifs.mix.clean.per_vol.csv"
# GRID_DIR = "/data/datasets/coremof_potentials_0.5A_N2/" 

# ENER_RANGE_DEFAULT = [-30, 0]
# GRAD_RANGE_DEFAULT = [0, 150]
# GAS_MOL_MASS = np.array([44.0095, 28.0134], dtype=np.float32)
GAS_MOL_MASS = np.array([28.0134], dtype=np.float32)
POOL_WORKERS = min(8, mp.cpu_count() or 1)

target_features = len(GAS_MOL_MASS)


def build_hist_dataset(
    ener_binwid: float,
    grad_binwid: float,
    ener_range: tuple[float, float],
    grad_range: tuple[float, float],
) -> hist2dDataset:
    df = pd.read_csv(TARGETS_CSV)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # # For MIX
    # targets_co2 = df["targets_CO2"].to_numpy()
    # targets_n2 = df["targets_N2"].to_numpy()
    # targets = np.stack([targets_co2, targets_n2], axis=1)
    
    # # for N2
    targets = df["targets"].to_numpy()
    
    
    names = df["names"].to_numpy()
    cifs = df["cifs"].to_numpy()

    fnames = [f"{name}.txt" for name in names]
    args = [
        (os.path.join(GRID_DIR, fname), ener_range, grad_range, ener_binwid, grad_binwid)
        for fname in fnames
    ]
    ctx = mp.get_context("spawn")
    # print("args", args)
    with ctx.Pool(processes=POOL_WORKERS) as pool:
        hist_entries = pool.starmap(get_2d_hist, args)

    hists = np.stack([entry["hist"] for entry in hist_entries], axis=0)
    dataset = hist2dDataset(
        names=np.array(names),
        targets=np.array(targets),
        hist=np.array(hists),
        cifs=np.array(cifs),
        gas_mol_mass=GAS_MOL_MASS,
    )
    return dataset


# Split ratios matching x3mat_pl.py
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

def prepare_dataloaders(dataset: hist2dDataset, batch_size: int = 64):
    total_size = len(dataset)
    # Two-step splitting to match x3mat_pl.py:
    # Step 1: Split test set with fixed seed=1234 (test set is always the same)
    test_len = int(total_size * TEST_RATIO)
    trainval_len = total_size - test_len
    generator_test = torch.Generator().manual_seed(1234)
    trainval_data, test_set = random_split(
        dataset,
        [trainval_len, test_len],
        generator=generator_test,
    )
    # Step 2: Split train/val with seed=1234
    train_len = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
    val_len = trainval_len - train_len
    generator_trainval = torch.Generator().manual_seed(1234)
    train_set, val_set = random_split(
        trainval_data,
        [train_len, val_len],
        generator=generator_trainval,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader

def objective(trial):
    ener_min = trial.suggest_categorical("ener_min", [-20.0, -30.0, -40.0, -50.0, -60.0])
    ener_range = (ener_min, 0.0)
    grad_max = trial.suggest_categorical("grad_min", [50.0, 100.0, 150.0, 200.0, 250.0, 300.0])
    grad_range = (0, grad_max)
    ener_binwid = trial.suggest_float("ener_binwid", 1.0, 4.0, step=0.5)
    grad_binwid = trial.suggest_float("grad_binwid", 10.0, 60.0, step=5.0)
    dataset = build_hist_dataset(ener_binwid, grad_binwid, ener_range, grad_range)
    
    sample_hist, _, _, _ = dataset[0]
    input_shape = sample_hist.shape
    
    train_dataloader, val_dataloader, _ = prepare_dataloaders(dataset)

    conv1_out_channels = trial.suggest_int('conv1_out_channels', 4, 256)
    conv2_out_channels = trial.suggest_int('conv2_out_channels', 4, 256)
    fc1_out_features = trial.suggest_int('fc1_out_features', 32, 1024)
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-2)

    model = CNNModel(conv1_out_channels, conv2_out_channels, fc1_out_features, input_shape).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_mae = float("inf")

    for epoch in range(100):
        model.train()
        train_loss = []
        for batch_idx, (hists, target, name, cif) in enumerate(train_dataloader):
            hists = hists.to(device).float()
            target = target.to(device).float()
            pred = model(hists)
            loss = criterion(pred.squeeze(), target.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())

        model.eval()
        val_loss = []
        val_mae = []
        with torch.no_grad():
            for batch_idx, (hists, target, name, cif) in enumerate(val_dataloader):
                hists = hists.to(device).float()
                target = target.to(device).float()
                pred = model(hists)
                loss = criterion(pred.squeeze(), target.float())
                val_loss.append(loss.item())
                val_mae.append(F.l1_loss(pred.squeeze(), target.float()).item())

        avg_train_loss = sum(train_loss) / max(len(train_loss), 1)
        avg_val_loss = sum(val_loss) / max(len(val_loss), 1)
        avg_val_mae = sum(val_mae) / max(len(val_mae), 1)

        print(
            f"[CNN] Epoch {epoch}: train_loss={avg_train_loss:.4f}, "
            f"val_loss={avg_val_loss:.4f}, val_mae={avg_val_mae:.4f}, "
            f"ener_binwid={ener_binwid}, grad_binwid={grad_binwid}, "
            f"ener_range={ener_range}, grad_range={grad_range}"
        )
        best_val_mae = min(best_val_mae, avg_val_mae)

    return best_val_mae


def objective_MLP(trial):
    ener_min = trial.suggest_float("ener_min", -60.0, -20.0, step=10.0)
    ener_range = (ener_min, 0.0)
    grad_max = trial.suggest_float("grad_max", 50.0, 300.0, step=50.0)
    grad_range = (0, grad_max)
    ener_binwid = trial.suggest_float("ener_binwid", 1.0, 4.0, step=0.5)
    grad_binwid = trial.suggest_float("grad_binwid", 10.0, 60.0, step=5.0)
    dataset = build_hist_dataset(ener_binwid, grad_binwid, ener_range, grad_range)
    
    sample_hist, _, _, _ = dataset[0]
    input_features = sample_hist.size
    
    train_dataloader, val_dataloader, _ = prepare_dataloaders(dataset)
                               
    fc1_features = trial.suggest_categorical('fc1_out_features', [16, 32, 64, 128, 256])
    fc2_features = trial.suggest_categorical('fc2_out_features', [16, 32, 64, 128, 256])
    fc3_features = trial.suggest_categorical('fc3_out_features', [16, 32, 64, 128, 256])
    dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.4)
    
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-2)

    model = fourLayerMLPModel(input_features, fc1_features, fc2_features, fc3_features, dropout_rate, target_features=target_features).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_mae = float("inf")

    for epoch in range(200):
        model.train()
        train_loss = []
        for batch_idx, (hists, target, name, cif) in enumerate(train_dataloader):
            hists = hists.to(device).float()
            target = target.to(device).float()
            pred = model(hists)
            loss = criterion(pred.squeeze(), target.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())

        model.eval()
        val_loss = []
        val_mae = []
        with torch.no_grad():
            for batch_idx, (hists, target, name, cif) in enumerate(val_dataloader):
                hists = hists.to(device).float()
                target = target.to(device).float()
                pred = model(hists)
                loss = criterion(pred.squeeze(), target.float())
                val_loss.append(loss.item())
                val_mae.append(F.l1_loss(pred.squeeze(), target.float()).item())

        avg_train_loss = sum(train_loss) / max(len(train_loss), 1)
        avg_val_loss = sum(val_loss) / max(len(val_loss), 1)
        avg_val_mae = sum(val_mae) / max(len(val_mae), 1)

        print(
            f"[MLP] Epoch {epoch}: train_loss={avg_train_loss:.4f}, "
            f"val_loss={avg_val_loss:.4f}, val_mae={avg_val_mae:.4f}, "
            f"ener_binwid={ener_binwid}, grad_binwid={grad_binwid}, "
            f"ener_range={ener_range}, grad_range={grad_range}"
        )
        best_val_mae = min(best_val_mae, avg_val_mae)

    return best_val_mae


if __name__ == "__main__":
    study = optuna.create_study()
    study.optimize(objective_MLP, n_trials=100)

    # Print the result
    best_params = study.best_params
    best_value = study.best_value
    print(f"Best parameters: {best_params}")
    print(f"Best value: {best_value}")
