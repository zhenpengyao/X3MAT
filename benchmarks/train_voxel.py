import torch
import random
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from torchmetrics.functional import r2_score
from retnet.model import CustomDataset, Flip, Rotate90, Reflect, Identity
from torch.utils.tensorboard import SummaryWriter
from retnet.model import LearningMethod, RetNet, init_weights
from torch.utils.data import random_split
from pymatgen.core import Structure
import os
import json
import pandas as pd
import joblib

# Fixed hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 1000
STEP_SIZE = 10

# # IZA hyperparameters
# OUT_CHANNEL = 32
# F1 = 32
# F2 = 10
# DROP_RATE = 0.29784976350964304
# LEARNING_RATE = 0.008119448721552939
# GAMMA = 0.7262188728268761
# OUT_FEATURES = 1
# # Best hyperparameters: {'out_channel': 32, 'f1': 32, 'f2': 10, 'drop_rate': 0.29784976350964304, 'lr': 0.008119448721552939, 'gamma': 0.7262188728268761}


# mix hyperparameters
OUT_CHANNEL = 120
F1 = 64
F2 = 30
DROP_RATE = 0.22902305654270622
LEARNING_RATE = 0.0010115782189594666
GAMMA = 0.45895815240456206
OUT_FEATURES = 2
# Best hyperparameters: {'out_channel': 120, 'f1': 64, 'f2': 30, 'drop_rate': 0.22902305654270622, 'lr': 0.0010115782189594666, 'gamma': 0.45895815240456206}


# # mof hyperparameters
# OUT_CHANNEL = 64
# F1 = 128
# F2 = 20
# DROP_RATE = 0.2029490331672853
# LEARNING_RATE = 0.0007197885595192593
# GAMMA = 0.5530411885073052
# OUT_FEATURES = 1
# # Best hyperparameters: {'out_channel': 64, 'f1': 128, 'f2': 20, 'drop_rate': 0.2029490331672853, 'lr': 0.0007197885595192593, 'gamma': 0.5530411885073052}


# Other settings
CHECKPOINT_DIR = "checkpoints/others/voxel_mof"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Split ratios matching x3mat_pl.py
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Seed for reproducibility (matching x3mat_pl.py)
SEED = 1234
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Early stopping configuration
EARLY_STOPPING_PATIENCE = 20

print(f"Using seed: {SEED}")

# Create checkpoint directory
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def load_data(dir_batch, path_to_csv):
    with open(f'{dir_batch}/names.json', 'r') as fhand:
        names = json.load(fhand)

    df = pd.read_csv(path_to_csv)
    selected_names = df["names"]
    cifs = df["cifs"]
    X = np.load(f'{dir_batch}/voxels.npy', mmap_mode='r')
    y = df['targets'].values.astype('float32')

    selected_indices = [names.index(name) for name in selected_names]
    X = X[selected_indices]
    selected_cifs = [cifs.iloc[i] for i in range(len(selected_names))]
    densities = []
    for cif_text in selected_cifs:
        structure = Structure.from_str(cif_text, fmt="cif")
        dens = float(structure.density)
        if not (dens > 0):
            raise ValueError("Computed density is non-positive.")
        densities.append(dens)

    return X, y, selected_names, np.array(densities, dtype=np.float32)

def load_data_mix(dir_batch, path_to_csv):
    with open(f'{dir_batch}/names.json', 'r') as fhand:
        names = json.load(fhand)

    df = pd.read_csv(path_to_csv)
    selected_names = df["names"]
    cifs = df["cifs"]
    X = np.load(f'{dir_batch}/voxels.npy', mmap_mode='r')
    
    targets_N2 = df['targets_N2'].values.astype('float32')
    targets_CO2 = df['targets_CO2'].values.astype('float32')
    y = np.stack([targets_CO2, targets_N2], axis=1)

    selected_indices = [names.index(name) for name in selected_names]
    X = X[selected_indices]

    selected_cifs = [cifs.iloc[i] for i in range(len(selected_names))]
    densities = []
    for cif_text in selected_cifs:
        structure = Structure.from_str(cif_text, fmt="cif")
        dens = float(structure.density)
        if not (dens > 0):
            raise ValueError("Computed density is non-positive.")
        densities.append(dens)

    return X, y, selected_names, np.array(densities, dtype=np.float32)

# Load training data
# X, y, names, densities = load_data( # IZA
#         'data/iza/zeolite_voxel',
#         'data/iza/targets_names_cifs.per_vol.csv',
#         )

# Uncomment for other datasets
X, y, names, densities = load_data_mix( # CoreMOF
        'data/coremof_voxel',
        'data/coremof/targets_names_cifs.mix.clean.per_vol.csv'
        )

# X, y, names, densities = load_data( # CoreMOF
#         'data/coremof_voxel',
#         'data/coremof/targets_names_cifs.mof.clean.per_vol.csv'
#         )

# Two-step splitting matching x3mat_pl.py (70/15/15)
total_size = len(X)

# Step 1: Split test set with fixed seed=1234
test_len = int(total_size * TEST_RATIO)
trainval_len = total_size - test_len
generator_test = torch.Generator().manual_seed(1234)
trainval_idx, idx_test = random_split(
    range(total_size), [trainval_len, test_len], generator=generator_test, 
)

# Step 2: Split train/val with seed=1234
train_len = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
val_len = trainval_len - train_len
generator_trainval = torch.Generator().manual_seed(SEED)
idx_train, idx_val = random_split(
    trainval_idx.indices, [train_len, val_len], generator=generator_trainval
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
densities_train = _select(densities, idx_train)
densities_val = _select(densities, idx_val)
densities_test = _select(densities, idx_test)

print(f"Dataset size: {len(X)}")
print(f"Using device: {DEVICE}")

# Transformations for standardization + data augmentation
standardization = transforms.Normalize(X_train.mean(), X_train.std())

augmentation = transforms.Compose([
    standardization,
    transforms.RandomChoice([Rotate90(), Flip(), Reflect(), Identity()]), # Data augmentation
    ])

# Adding a channel dimension required for CNN
X_train = X_train.reshape(X_train.shape[0], 1, *X_train.shape[1:])
X_val = X_val.reshape(X_val.shape[0], 1, *X_val.shape[1:])
X_test = X_test.reshape(X_test.shape[0], 1, *X_test.shape[1:])


# Create the dataloaders
train_loader = DataLoader(
        CustomDataset(X=X_train, y=y_train, transform_X=augmentation),
        # batch_size=BATCH_SIZE, shuffle=True, pin_memory=True, drop_last=True
                batch_size=BATCH_SIZE, shuffle=True, pin_memory=True, 
        )

val_loader = DataLoader(
        CustomDataset(X=X_val, y=y_val, transform_X=standardization),
        batch_size=BATCH_SIZE, pin_memory=True,
        )

test_loader = DataLoader(
        CustomDataset(X=X_test, y=y_test, transform_X=standardization),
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
    gamma=GAMMA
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
best_checkpoint_path = None

# Early stopping variables
early_stopping_counter = 0
best_model_state = None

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
    
    # Save best model checkpoint based on validation MAE with early stopping
    if val_mae < best_val_mae:
        best_val_mae = val_mae
        best_val_loss = avg_val_loss
        best_val_r2 = val_r2
        early_stopping_counter = 0
        best_model_state = model.net.state_dict().copy()
        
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
        best_checkpoint_path = checkpoint_path
        print(f"Epoch {epoch}: New best model saved! Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Val MAE: {val_mae:.6f}, Val R2: {val_r2:.6f}")
    else:
        early_stopping_counter += 1
        print(f"Epoch {epoch}: Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Val MAE: {val_mae:.6f}, Val R2: {val_r2:.6f} (patience: {early_stopping_counter}/{EARLY_STOPPING_PATIENCE})")
    
    # Early stopping check
    if early_stopping_counter >= EARLY_STOPPING_PATIENCE:
        print(f"\nEarly stopping triggered after {epoch + 1} epochs (no improvement for {EARLY_STOPPING_PATIENCE} epochs)")
        if best_model_state is not None:
            model.net.load_state_dict(best_model_state)
        break

# Load best model for evaluation
if best_model_state is not None:
    net.load_state_dict(best_model_state)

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

# Load best model and evaluate on test set
if best_checkpoint_path is not None:
    checkpoint = torch.load(best_checkpoint_path, map_location=DEVICE)
    net.load_state_dict(checkpoint['model_state_dict'])

net.eval()
test_losses = []
test_predictions = []
test_targets = []
with torch.no_grad():
    for data, target in test_loader:
        data, target = data.to(DEVICE), target.to(DEVICE)
        output = net(data)
        loss = criterion(output, target)
        test_losses.append(loss.item())
        test_predictions.append(output.cpu())
        test_targets.append(target.cpu())

test_pred = torch.cat(test_predictions)
test_true = torch.cat(test_targets)
test_pred = test_pred.view(test_pred.size(0), -1)
test_true = test_true.view(test_true.size(0), -1)

# ====== Only applied in MOF N2 dataset ======
CM3PERCM3_TO_GL = 1.24915
test_pred = test_pred * CM3PERCM3_TO_GL
test_true = test_true * CM3PERCM3_TO_GL
# ====== End of MOF N2 adjustment ======

if test_pred.shape != test_true.shape:
    raise ValueError(f"Prediction and target shapes differ: {test_pred.shape} vs {test_true.shape}")

# g/L metrics
test_mae = torch.mean(torch.abs(test_pred - test_true)).item()
test_rmse = torch.sqrt(torch.mean((test_pred - test_true) ** 2)).item()
test_r2 = r2_score(test_pred.view(-1), test_true.view(-1)).item()
test_mape = torch.mean(torch.abs(test_pred - test_true) / torch.clamp(test_true.abs(), min=1e-8)).item() * 100.0

# cm³/g metrics
densities_tensor = torch.tensor(densities_test, dtype=test_pred.dtype).view(-1, 1)
if densities_tensor.shape[0] != test_pred.shape[0]:
    raise ValueError("Density count does not match number of test samples.")
if densities_tensor.shape[1] == 1 and test_pred.shape[1] > 1:
    densities_tensor = densities_tensor.expand(test_pred.shape[0], test_pred.shape[1])
elif densities_tensor.shape[1] != test_pred.shape[1]:
    raise ValueError("Density shape does not match prediction shape.")

dim = test_pred.shape[1]
if dim == 1:
    gas_mol_mass = torch.tensor([28.0134], device=test_pred.device) # N2
elif dim == 2:
    gas_mol_mass = torch.tensor([44.0095, 28.0134], device=test_pred.device) # CO2, N2
else:
    raise ValueError(f"Unsupported target dimension {dim} for metric conversion. Expected 1 or 2.")

CMP_PER_MOL = 22414.0
factor = CMP_PER_MOL / gas_mol_mass.view(1, -1) / (densities_tensor * 1000.0)
preds_cm3g = test_pred * factor
targets_cm3g = test_true * factor
cm3_diff = preds_cm3g - targets_cm3g
cm3_flat_diff = cm3_diff.view(-1)
cm3_mae = torch.mean(torch.abs(cm3_flat_diff)).item()
cm3_rmse = torch.sqrt(torch.mean(cm3_flat_diff ** 2)).item()
cm3_r2 = r2_score(preds_cm3g.view(-1), targets_cm3g.view(-1)).item()
cm3_denom = torch.clamp(targets_cm3g.view(-1).abs(), min=1e-8)
cm3_mape = torch.mean(torch.abs(cm3_flat_diff) / cm3_denom).item() * 100.0

print(f"\nTraining completed!")
print(f"Best validation MAE: {best_val_mae:.6f}")
print(f"Best validation loss: {best_val_loss:.6f}")
print(f"Best validation R2: {best_val_r2:.6f}")
print(f"Best model saved to: {best_checkpoint_path}")
print(f"Training history saved to: {history_path}")
print(
    f"Test (g/L) MAE: {test_mae:.6f}, "
    f"RMSE: {test_rmse:.6f}, "
    f"R2: {test_r2:.6f}, "
    f"MAPE: {test_mape:.6f}%"
)
print(
    f"Test (cm3/g) MAE: {cm3_mae:.6f}, "
    f"RMSE: {cm3_rmse:.6f}, "
    f"R2: {cm3_r2:.6f}, "
    f"MAPE: {cm3_mape:.6f}%"
)
