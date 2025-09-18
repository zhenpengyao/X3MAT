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

# For reproducible results.
# See also -> https://pytorch.org/docs/stable/notes/randomness.html
np.random.seed(42)
torch.manual_seed(42)
random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def minmax_target(targets):
    min_target = np.min(targets)
    max_target = np.max(targets)
    targets = np.array(targets)
    targets = (targets - min_target) / (max_target - min_target)
    print("min target", min_target)
    print("max target", max_target)
    
    return targets


def log_target(targets, scale_factor=1): #1000 for lza, 0.05 for coremof
    import math
    targets = np.array(targets) * scale_factor
    targets = np.array(targets) + 1
    targets = [math.log(x) for x in targets]
    
    return np.array(targets)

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

# X, y, names = load_data( # IZA
#         'data/lza_zeolite_voxel_nostd',
#         'datasets/targets_names_cifs.unitvol.zeolite.order.nostd.csv',
#         )

X, y, names = load_data( # IZA
        'data/lza_zeolite_voxel',
        'data/iza/targets_names_cifs.std.csv',
        )

# X, y, names = load_data( # CoreMOF
#         'data/coremof_voxel',
#         'data/coremof/targets_names_cifs.mof.clean.cc.csv'
#         )


# y = log_target(y, 1000)
# y = minmax_target(y).astype('float32')
# y = y.astype('float32')

train_size = int(0.8 * len(X))
test_size = len(X) - train_size
X_train, X_val = random_split(
    X, [train_size, test_size]
    )
y_train, y_val = random_split(
    y, [train_size, test_size]
    )
names_train, names_val = random_split(
    names, [train_size, test_size]
    )

X_train = X_train.dataset
X_val = X_val.dataset
y_train = y_train.dataset
y_val = y_val.dataset
names_train = names_train.dataset
names_val = names_val.dataset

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
        batch_size=32, shuffle=True, pin_memory=True,
        )

val_loader = DataLoader(
        CustomDataset(X=X_val, y=y_val, transform_X=standardization),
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
        "out_features": 1
    }

    net = RetNet(**model_params).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(net.parameters(), lr=lr)

    # Define the learning rate scheduler.
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=10,
        gamma=gamma, verbose=False
    )

    # Initialize weights.
    net.apply(lambda m: init_weights(m, a=0.01))

    # Initialize bias of the last layer with E[y_train].
    torch.nn.init.constant_(net.fc[-1].bias, y_train.mean())

    model = LearningMethod(net, optimizer, criterion) 

    # Train the model
    mae = model.train(
        train_loader=train_loader, val_loader=val_loader,
        metric=r2_score, epochs=300, scheduler=scheduler,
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