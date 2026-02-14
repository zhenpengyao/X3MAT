import torch
import random
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from torcheval.metrics.functional import r2_score
from retnet.model import CustomDataset, Flip, Rotate90, Reflect, Identity
from torch.utils.tensorboard import SummaryWriter
from retnet.model import LearningMethod, RetNet, init_weights
from torch.utils.data import random_split

import json
import pandas as pd


np.random.seed(42)
torch.manual_seed(42)
random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data(dir_batch, path_to_csv):
    with open(f'{dir_batch}/names.json', 'r') as fhand:
        names = json.load(fhand)

    df = pd.read_csv(path_to_csv)
    selected_names = df["names"]
    X = np.load(f'{dir_batch}/voxels.npy', mmap_mode='r')
    y = df['targets'].values.astype('float32')

    selected_indices = [names.index(name) for name in selected_names]
    X = X[selected_indices]

    return X, y, selected_names

def load_data_mix(dir_batch, path_to_csv):
    with open(f'{dir_batch}/names.json', 'r') as fhand:
        names = json.load(fhand)

    df = pd.read_csv(path_to_csv)
    selected_names = df["names"]
    X = np.load(f'{dir_batch}/voxels.npy', mmap_mode='r')
    
    targets_N2 = df['targets_N2'].values.astype('float32')
    targets_CO2 = df['targets_CO2'].values.astype('float32')
    y = np.stack([targets_CO2, targets_N2], axis=1)

    selected_indices = [names.index(name) for name in selected_names]
    X = X[selected_indices]

    return X, y, selected_names

# Load training data.

X, y, names = load_data( # IZA
        'data/iza/zeolite_voxel',
        'data/iza/targets_names_cifs.per_vol.csv',
        )

# X, y, names = load_data( # CoreMOF
#         'data/coremof_voxel',
#         'data/coremof/targets_names_cifs.mof.clean.per_vol.csv'
#         )


# X, y, names = load_data_mix( # CoreMOF
#         'data/coremof_voxel',
#         'data/coremof/targets_names_cifs.mix.clean.per_vol.csv'
#         )
out_features = 1

# Split ratios matching x3mat_pl.py
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

total_size = len(X)
# Two-step splitting to match x3mat_pl.py:
# Step 1: Split test set with fixed seed=1234 (test set is always the same)
test_len = int(total_size * TEST_RATIO)
trainval_len = total_size - test_len
generator_test = torch.Generator().manual_seed(1234)
idx_trainval, idx_test = random_split(
    range(total_size),
    [trainval_len, test_len],
    generator=generator_test,
)
# Step 2: Split train/val with seed=42
train_len = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
val_len = trainval_len - train_len
generator_trainval = torch.Generator().manual_seed(1234)
idx_train, idx_val = random_split(
    idx_trainval,
    [train_len, val_len],
    generator=generator_trainval,
)

def _select(arr, subset):
    indices = subset.indices if hasattr(subset, "indices") else subset
    return arr[indices]

X_train = _select(X, idx_train)
X_val = _select(X, idx_val)
X_test = _select(X, idx_test)

y_train = _select(y, idx_train)
y_val = _select(y, idx_val)
y_test = _select(y, idx_test)

names_train = _select(np.array(names), idx_train)
names_val = _select(np.array(names), idx_val)
names_test = _select(np.array(names), idx_test)

# Transformations for standardization + data augmentation.
standardization = transforms.Normalize(X_train.mean(), X_train.std())

augmentation = transforms.Compose([
    standardization,
    transforms.RandomChoice([Rotate90(), Flip(), Reflect(), Identity()]), # Data augmentation
    ])

# Adding a channel dimension required for CNN.
X_train, X_val = [X.reshape(X.shape[0], 1, *X.shape[1:]) for X in [X_train, X_val]]

# Create the dataloaders.
train_loader = DataLoader(
        CustomDataset(X=X_train, y=y_train, transform_X=augmentation),
        batch_size=32, shuffle=True, pin_memory=True, drop_last=True
        )

val_loader = DataLoader(
        CustomDataset(X=X_val, y=y_val, transform_X=standardization),
        batch_size=32, pin_memory=True,
        )

test_loader = DataLoader(
        CustomDataset(X=X_test, y=y_test, transform_X=standardization),
        batch_size=32, pin_memory=True,
        )

import optuna

def objective(trial):
    # Suggest hyperparameters
    out_channel = trial.suggest_categorical('out_channel', [32, 64, 120, 180, 240, 360]) # original paper : 120
    f1 = trial.suggest_categorical('f1', [16, 32, 64, 84, 128, 256]) # original paper : 84
    f2 = trial.suggest_categorical('f2', [10, 20, 30, 40, 50, 60]) # original paper : 20
    drop_rate = trial.suggest_float('drop_rate', 0.1, 0.5) # original paper : 0.3
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-2) # original paper : 1e-3
    gamma = trial.suggest_float('gamma', 0.1, 0.9) # original paper : 0.5

    # Define the architecture, loss and optimizer.
    model_params = {
        "out_channel": out_channel, 
        "f1" : f1, 
        "f2" : f2, 
        "drop_rate" : drop_rate,
        "out_features": out_features
    }

    net = RetNet(**model_params).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(net.parameters(), lr=lr)

    # Define the learning rate scheduler.
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=10,
        gamma=gamma, 
    )

    # Initialize weights.
    net.apply(lambda m: init_weights(m, a=0.01))

    # Initialize bias of the last layer with E[y_train].
    torch.nn.init.constant_(net.fc[-1].bias, y_train.mean())

    model = LearningMethod(net, optimizer, criterion) 

    # Train the model
    mae = model.train(
        train_loader=train_loader, val_loader=val_loader,
        metric=r2_score, epochs=200, scheduler=scheduler,
        device=device, verbose=False, val_loss_freq=1
    )

    # # Calculate MAE on the whole validation set.
    # predictions = [model.predict(x.to(device)) for x, _ in val_loader]
    # y_pred = torch.concatenate(predictions)
    # y_true = torch.tensor(y_val).reshape(len(y_val), -1).to(device)
    # mae = torch.nn.L1Loss()(input=y_pred, target=y_true).item()
    # print(f'MAE for validation set: {mae}')

    return mae

# Create a study and optimize the objective function
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=100)

# Print the best hyperparameters
print(f'Best hyperparameters: {study.best_params}')
