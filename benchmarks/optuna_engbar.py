from __future__ import annotations

import os
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from torch import nn
import optuna

from torch.nn import functional as F
from pymatgen.core import Structure
import warnings

from process_2d_hist import hist2dDataset, get_2d_hist

torch.manual_seed(1234)

# TARGETS_CSV = "data/coremof/targets_names_cifs.mix.clean.per_vol.csv"
# GRID_DIR = "/data/datasets/coremof_potentials_0.5A_N2/" 
# GAS_MOL_MASS = np.array([44.0095, 28.0134], dtype=np.float32)

TARGETS_CSV = "data/iza/targets_names_cifs.per_vol.csv"
GRID_DIR = "/data/datasets/iza_potential_0.5A_N2/" 
GAS_MOL_MASS = np.array([28.0134], dtype=np.float32)

ENER_RANGE_DEFAULT = [-30, 0] # not used
GRAD_RANGE_DEFAULT = [0, 150]  # not used
GRAD_BINWID_DEFAULT = 25.0


CMP_PER_MOL = 22414.0
POOL_WORKERS = min(8, mp.cpu_count() or 1)
output_size = 1

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_layers, dropout=0.5):
        super(MLP, self).__init__()
        self.hidden_layers = nn.ModuleList()
        self.n_layers = n_layers

        # Input layer
        self.hidden_layers.append(nn.Linear(input_size, hidden_size))
        
        # Hidden layers
        for i in range(n_layers):
            self.hidden_layers.append(nn.Linear(hidden_size, hidden_size))
        
        # Output layer
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        for i in range(self.n_layers):
            x = self.hidden_layers[i](x)
            x = self.relu(x)
            if i == 0:
                x = self.dropout(x)
        
        x = self.output_layer(x)
        return x


class fourLayerMLPModel(nn.Module):
    def __init__(self, input_features, fc1_out_features, fc2_out_features, fc3_out_features, dropout_rate, target_features=1):
        super(fourLayerMLPModel, self).__init__()
        self.fc1 = nn.Linear(input_features, fc1_out_features)
        self.fc2 = nn.Linear(fc1_out_features, fc2_out_features)
        self.fc3 = nn.Linear(fc2_out_features, fc3_out_features)
        self.fc4 = nn.Linear(fc3_out_features, target_features)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build_hist_dataset(
    ener_binwid: float,
    grad_binwid: float,
    ener_range: tuple[float, float],
    grad_range: tuple[float, float],
) -> hist2dDataset:
    df = pd.read_csv(TARGETS_CSV)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # targets_co2 = df["targets_CO2"].to_numpy()
    # targets_n2 = df["targets_N2"].to_numpy()
    # targets = np.stack([targets_co2, targets_n2], axis=1)
    targets = df["targets"].to_numpy()
    names = df["names"].to_numpy()
    cifs = df["cifs"].to_numpy()

    fnames = [f"{name}.txt" for name in names]
    args = [
        (os.path.join(GRID_DIR, fname), ener_range, grad_range, ener_binwid, grad_binwid)
        for fname in fnames
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=POOL_WORKERS) as pool:
        hist_entries = list(pool.starmap(get_2d_hist, args))

    hists = np.stack([entry["hist"] for entry in hist_entries], axis=0)
    dataset = hist2dDataset(
        names=np.array(names),
        targets=np.array(targets),
        hist=np.array(hists),
        cifs=np.array(cifs),
        gas_mol_mass=GAS_MOL_MASS,
    )
    dataset.hist = torch.tensor(dataset.hist).sum(dim=2)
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
    return train_set, val_set, test_set, train_loader, val_loader, test_loader

def objective(trial):
    ener_min = trial.suggest_float("ener_min", -60.0, -20.0, step=10.0)
    ener_range = (ener_min, 0.0)
    ener_binwid = trial.suggest_float("ener_binwid", 1.0, 4.0, step=0.5)
    dataset = build_hist_dataset(ener_binwid, GRAD_BINWID_DEFAULT, ener_range, GRAD_RANGE_DEFAULT)
    train_set, val_set, test_set, train_dataloader, val_dataloader, _ = prepare_dataloaders(dataset)
    bar_number = train_set[0][0].shape[0]

    fc1_features = trial.suggest_categorical('fc1_out_features', [16, 32, 64, 128, 256])
    fc2_features = trial.suggest_categorical('fc2_out_features', [16, 32, 64, 128, 256])
    fc3_features = trial.suggest_categorical('fc3_out_features', [16, 32, 64, 128, 256])
    dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.4)
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-2)

    input_size = bar_number

    model = fourLayerMLPModel(
        input_size,
        fc1_features,
        fc2_features,
        fc3_features,
        dropout_rate,
        target_features=output_size,
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_mae = float("inf")

    for epoch in range(100):
        model.train()
        train_loss = []
        for engbar, target, name, cif in train_dataloader:
            engbar = engbar.to(device).float()
            target = target.to(device).float()
            pred = model(engbar)
            loss = criterion(pred.view(pred.size(0), -1), target.view(target.size(0), -1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss.append(loss.item())

        model.eval()
        val_loss = []
        val_mae = []
        with torch.no_grad():
            for engbar, target, name, cif in val_dataloader:
                engbar = engbar.to(device).float()
                target = target.to(device).float()
                pred = model(engbar)
                loss = criterion(pred.view(pred.size(0), -1), target.view(target.size(0), -1))
                val_loss.append(loss.item())
                val_mae.append(F.l1_loss(pred.view(pred.size(0), -1), target.view(target.size(0), -1)).item())

        avg_train_loss = sum(train_loss) / max(len(train_loss), 1)
        avg_val_loss = sum(val_loss) / max(len(val_loss), 1)
        avg_val_mae = sum(val_mae) / max(len(val_mae), 1)
        print(
            f"[MLP] Epoch {epoch}: train_loss={avg_train_loss:.4f}, "
            f"val_loss={avg_val_loss:.4f}, val_mae={avg_val_mae:.4f}, "
            f"ener_binwid={ener_binwid}, ener_range={ener_range}, "
        )
        best_val_mae = min(best_val_mae, avg_val_mae)

    return best_val_mae


def objective_LASSO(trial): # NOT USED, accuracy is worse than MLP
    from sklearn.linear_model import Lasso
    ener_min = trial.suggest_categorical("ener_min", [-20.0, -30.0, -40.0, -50.0, -60.0])
    ener_range = (ener_min, 0.0)
    ener_binwid = trial.suggest_float("ener_binwid", 1.0, 4.0, step=0.5)
    dataset = build_hist_dataset(ener_binwid, GRAD_BINWID_DEFAULT, ener_range, GRAD_RANGE_DEFAULT)
    train_set, val_set, test_set, _,_,_ = prepare_dataloaders(dataset)

    alpha = trial.suggest_float('alpha', 1e-5, 1, log=True)

    model = Lasso(alpha=alpha, max_iter=10000)

    def subset_to_arrays(subset):
        feats = []
        targets = []
        for i in range(len(subset)):
            engbar, target, name, cif = subset[i]
            eng_tensor = engbar if isinstance(engbar, torch.Tensor) else torch.tensor(engbar)
            tgt_tensor = target if isinstance(target, torch.Tensor) else torch.tensor(target)
            feats.append(eng_tensor.view(-1).numpy())
            targets.append(tgt_tensor.numpy())
        feats = np.stack(feats)
        targets = np.stack(targets)
        return feats, targets

    engbar_train, target_train = subset_to_arrays(train_set)
    engbar_val, target_val = subset_to_arrays(val_set)

    model.fit(engbar_train, target_train)
    val_pred = model.predict(engbar_val)
    loss = np.mean(np.abs(val_pred - target_val))
    return loss

if __name__ == "__main__":
    study = optuna.create_study()
    study.optimize(objective, n_trials=100)

    best_params = study.best_params
    best_value = study.best_value
    print(f"Best parameters: {best_params}")
    print(f"Best value: {best_value}")
