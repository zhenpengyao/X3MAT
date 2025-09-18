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
import os
import json
import pandas as pd
import joblib

# Fixed hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 200
# LEARNING_RATE = 2.4684840792933e-05
# GAMMA = 0.42857719288747903
LEARNING_RATE = 0.001097503515596186
GAMMA = 0.1601804457899252
STEP_SIZE = 10

# Model hyperparameters
# OUT_CHANNEL = 360
# F1 = 32
# F2 = 60
# DROP_RATE = 0.2975600161402949
# OUT_FEATURES = 1

OUT_CHANNEL = 360
F1 = 256
F2 = 10
DROP_RATE = 0.18594366508816068
OUT_FEATURES = 2

# Other settings
CHECKPOINT_DIR = "checkpoints/others/voxel_mix_per_mass"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# For reproducible results
np.random.seed(42)
torch.manual_seed(42)
random.seed(42)

# Create checkpoint directory
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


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

# Load training data
# X, y, names = load_data( # IZA
#         'data/lza_zeolite_voxel',
#         'data/iza/targets_names_cifs.std.csv',
#         )

# Uncomment for other datasets
X, y, names = load_data_mix( # CoreMOF
        'data/coremof_voxel',
        'data/coremof/targets_names_cifs.mix.clean.per_mass.csv'
        )

# Target preprocessing (uncomment if needed)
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

print(f"Dataset size: {len(X)}")
print(f"Training set size: {train_size}")
print(f"Validation set size: {test_size}")
print(f"Using device: {DEVICE}")

# Transformations for standardization + data augmentation
standardization = transforms.Normalize(X_train.mean(), X_train.std())

augmentation = transforms.Compose([
    standardization,
    transforms.RandomChoice([Rotate90(), Flip(), Reflect(), Identity()]), # Data augmentation
    ])

# Adding a channel dimension required for CNN
X_train, X_val = [X.reshape(X.shape[0], 1, *X.shape[1:]) for X in [X_train, X_val]]

# Create the dataloaders
train_loader = DataLoader(
        CustomDataset(X=X_train, y=y_train, transform_X=augmentation),
        batch_size=BATCH_SIZE, shuffle=True, pin_memory=True,
        )

val_loader = DataLoader(
        CustomDataset(X=X_val, y=y_val, transform_X=standardization),
        batch_size=BATCH_SIZE, pin_memory=True,
        )

# Define the architecture, loss and optimizer
model_params = {
    "out_channel": OUT_CHANNEL, 
    "f1" : F1, 
    "f2" : F2, 
    "drop_rate" : DROP_RATE,
    "out_features": OUT_FEATURES
}

net = RetNet(**model_params).to(DEVICE)
criterion = nn.MSELoss()
optimizer = optim.Adam(net.parameters(), lr=LEARNING_RATE)

# Define the learning rate scheduler
scheduler = optim.lr_scheduler.StepLR(
    optimizer, step_size=STEP_SIZE,
    gamma=GAMMA, verbose=False
)

# Initialize weights
net.apply(lambda m: init_weights(m, a=0.01))

# Initialize bias of the last layer with E[y_train]
torch.nn.init.constant_(net.fc[-1].bias, y_train.mean())

model = LearningMethod(net, optimizer, criterion) 

model_name = f"retnet_out_{OUT_CHANNEL}_f1_{F1}_f2_{F2}_drop_{DROP_RATE}_lr_{LEARNING_RATE}"
print(f"Model: {model_name}")

# Training variables
best_val_loss = float('inf')
best_val_mae = float('inf')
best_val_r2 = float('-inf')
all_train_loss = []
all_val_loss = []
all_val_mae = []
all_val_r2 = []

# Custom training loop to save best checkpoints
for epoch in range(NUM_EPOCHS):
    # Training phase
    model.net.train()
    train_losses = []
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(DEVICE), target.to(DEVICE)
        
        optimizer.zero_grad()
        output = model.net(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        train_losses.append(loss.item())
    
    # Validation phase
    model.net.eval()
    val_losses = []
    val_predictions = []
    val_targets = []
    
    with torch.no_grad():
        model.net.eval()
        for data, target in val_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            output = model.net(data)
            loss = criterion(output, target)
            val_losses.append(loss.item())
            
            val_predictions.append(output)
            val_targets.append(target)
    
    # Calculate metrics
    avg_train_loss = sum(train_losses) / len(train_losses)
    avg_val_loss = sum(val_losses) / len(val_losses)
    
    # Concatenate all predictions and targets
    y_pred = torch.cat(val_predictions)
    y_true = torch.cat(val_targets)
    
    val_mae = torch.nn.L1Loss()(y_pred, y_true).item()
    val_r2 = r2_score(y_pred.flatten(), y_true.flatten()).item()
    
    # Update learning rate
    scheduler.step()
    
    # Store history
    all_train_loss.append(avg_train_loss)
    all_val_loss.append(avg_val_loss)
    all_val_mae.append(val_mae)
    all_val_r2.append(val_r2)
    
    # Save best model checkpoint based on validation MAE
    if val_mae < best_val_mae:
        best_val_mae = val_mae
        best_val_loss = avg_val_loss
        best_val_r2 = val_r2
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.net.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'val_mae': val_mae,
            'val_r2': val_r2,
            'model_params': model_params,
            'hyperparams': {
                'batch_size': BATCH_SIZE,
                'learning_rate': LEARNING_RATE,
                'gamma': GAMMA,
                'step_size': STEP_SIZE
            }
        }
        
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"best_{model_name}.pth")
        torch.save(checkpoint, checkpoint_path)
        print(f"Epoch {epoch}: New best model saved! Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Val MAE: {val_mae:.6f}, Val R2: {val_r2:.6f}")
    else:
        print(f"Epoch {epoch}: Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Val MAE: {val_mae:.6f}, Val R2: {val_r2:.6f}")

# Save final training history
history = {
    'train_loss': all_train_loss,
    'val_loss': all_val_loss,
    'val_mae': all_val_mae,
    'val_r2': all_val_r2,
    'best_val_mae': best_val_mae,
    'best_val_loss': best_val_loss,
    'best_val_r2': best_val_r2
}
history_path = os.path.join(CHECKPOINT_DIR, f"training_history_{model_name}.pkl")
joblib.dump(history, history_path)

print(f"\nTraining completed!")
print(f"Best validation MAE: {best_val_mae:.6f}")
print(f"Best validation loss: {best_val_loss:.6f}")
print(f"Best validation R2: {best_val_r2:.6f}")
print(f"Best model saved to: {checkpoint_path}")
print(f"Training history saved to: {history_path}")
