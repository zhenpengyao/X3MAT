import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torch import nn
from tqdm import tqdm
import math
import joblib
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import random_split
import os
import random
from torchmetrics.functional import r2_score
from process_homology import homoDataset

# N2 hyperparameters
MODEL_TYPE = "MLP"  # "CNN" or "MLP"
BATCH_SIZE = 64
NUM_EPOCHS = 1000
# LEARNING_RATE = 0.0014506106159168242
# LEARNING_RATE = 0.006074327379058308
NUM_WORKERS = 2


# CNN hyperparameters
CONV1_OUT_CHANNELS = 64
CONV2_OUT_CHANNELS = 128
FC1_OUT_FEATURES = 256

# Other settings
CHECKPOINT_DIR = "checkpoints/others/homology_mof"

# Seed for reproducibility (matching x3mat_pl.py)
SEED = 42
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


class CNNModel(nn.Module):
    def __init__(self, conv1_out_channels, conv2_out_channels, fc1_out_features):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv2d(2, conv1_out_channels, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(conv1_out_channels, conv2_out_channels, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(conv2_out_channels * 12 * 12, fc1_out_features)
        self.fc2 = nn.Linear(fc1_out_features, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class fourLayerMLPModel(nn.Module):
    # linear -> relu -> dropout -> linear -> relu -> linear -> relu -> linear
    def __init__(self, fc1_out_features, fc2_out_features, fc3_out_features, dropout_rate, target_features=1):
        super(fourLayerMLPModel, self).__init__()
        self.fc1 = nn.Linear(5000, fc1_out_features)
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

# Load dataset
dataset = joblib.load("data/coremof/homology.mix.per_vol.pkl")
sample_target = dataset[0][1]
target_dim = sample_target.shape[-1] if hasattr(sample_target, "shape") and len(sample_target.shape) > 0 else 1

# # MOF hyperparameters
# LEARNING_RATE = 0.0025241670482732954
# FC1_OUT_FEATURES = 256
# FC2_OUT_FEATURES = 16
# FC3_OUT_FEATURES = 256
# DROPOUT_RATE = 0.3535600911599929
# TARGET_FEATURES = target_dim
# #Best parameters: {'fc1_out_features': 256, 'fc2_out_features': 16, 'fc3_out_features': 256, 'dropout_rate': 0.3535600911599929, 'lr': 0.0025241670482732954}

# MIX hyperparameters
LEARNING_RATE = 0.0010089543599320536
FC1_OUT_FEATURES = 256
FC2_OUT_FEATURES = 128
FC3_OUT_FEATURES = 256
DROPOUT_RATE = 0.19650139633057628
TARGET_FEATURES = target_dim
# Best parameters: {'fc1_out_features': 256, 'fc2_out_features': 128, 'fc3_out_features': 256, 'dropout_rate': 0.19650139633057628, 'lr': 0.0010089543599320536}

# # Zeolite hyperparameters
# LEARNING_RATE = 0.008967674627103834
# FC1_OUT_FEATURES = 16
# FC2_OUT_FEATURES = 64
# FC3_OUT_FEATURES = 128
# DROPOUT_RATE = 0.34326909729074273
# TARGET_FEATURES = target_dim
# # {'fc1_out_features': 16, 'fc2_out_features': 64, 'fc3_out_features': 128, 'dropout_rate': 0.34326909729074273, 'lr': 0.008967674627103834}

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Split ratios matching x3mat_pl.py
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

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
# Step 2: Split train/val with seed=1234 (consistent with x3mat_pl.py)
train_set_size = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
val_set_size = trainval_len - train_set_size
generator_trainval = torch.Generator().manual_seed(SEED)
train_set, val_set = random_split(
    trainval_data,
    [train_set_size, val_set_size],
    generator=generator_trainval,
)
test_set_size = test_len

print(f"Dataset size: {len(dataset)}")
print(f"Training set size: {train_set_size}")
print(f"Validation set size: {val_set_size}")
print(f"Test set size: {test_set_size}")
print(f"Using device: {DEVICE}")

# Create dataloaders
train_dataloader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_dataloader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_dataloader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# Initialize model
if MODEL_TYPE == "CNN":
    model = CNNModel(CONV1_OUT_CHANNELS, CONV2_OUT_CHANNELS, FC1_OUT_FEATURES).to(DEVICE)
    model_name = f"homology_cnn_conv1_{CONV1_OUT_CHANNELS}_conv2_{CONV2_OUT_CHANNELS}_fc1_{FC1_OUT_FEATURES}"
elif MODEL_TYPE == "MLP":
    model = fourLayerMLPModel(FC1_OUT_FEATURES, FC2_OUT_FEATURES, FC3_OUT_FEATURES, DROPOUT_RATE, TARGET_FEATURES).to(DEVICE)
    model_name = f"homology_mlp_fc1_{FC1_OUT_FEATURES}_fc2_{FC2_OUT_FEATURES}_fc3_{FC3_OUT_FEATURES}_dropout_{DROPOUT_RATE}"

print(f"Model: {model_name}")

# Initialize loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Training variables
best_val_loss = float('inf')
best_val_mae = float('inf')
all_train_loss = []
all_val_loss = []
all_val_mae = []
best_checkpoint_path = None

# Early stopping variables
early_stopping_counter = 0
best_model_state = None

# Training loop
for epoch in range(NUM_EPOCHS):
    # Training phase
    model.train()
    train_loss = []
    
    for batch_idx, (homos, target, name, density, valid) in enumerate(train_dataloader):
        # Skip invalid samples
        valid_mask = valid.bool()
        if not valid_mask.any():
            continue
        homos = homos[valid_mask].to(DEVICE).float()
        target = target[valid_mask].to(DEVICE).float()
        pred = model(homos)
        loss = criterion(pred.squeeze(), target.float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss.append(loss.item())

    # Validation phase
    model.eval()
    val_loss = []
    val_mae = []
    
    with torch.no_grad():
        model.eval()
        for batch_idx, (homos, target, name, density, valid) in enumerate(val_dataloader):
            # Skip invalid samples
            valid_mask = valid.bool()
            if not valid_mask.any():
                continue
            homos = homos[valid_mask].to(DEVICE).float()
            target = target[valid_mask].to(DEVICE).float()
            pred = model(homos)
            loss = criterion(pred.squeeze(), target.float())
            val_loss.append(loss.item())
            val_mae.append(torch.mean(torch.abs(pred.squeeze() - target.float())).item())

    # Calculate averages
    avg_train_loss = sum(train_loss) / len(train_loss)
    avg_val_loss = sum(val_loss) / len(val_loss)
    avg_val_mae = sum(val_mae) / len(val_mae)
    
    all_train_loss.append(avg_train_loss)
    all_val_loss.append(avg_val_loss)
    all_val_mae.append(avg_val_mae)
    
    # Save best model checkpoint with early stopping
    if avg_val_mae < best_val_mae:
        best_val_mae = avg_val_mae
        best_val_loss = avg_val_loss
        early_stopping_counter = 0
        best_model_state = model.state_dict().copy()
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'val_mae': avg_val_mae,
            'model_params': {
                'model_type': MODEL_TYPE,
                'conv1_out_channels': CONV1_OUT_CHANNELS if MODEL_TYPE == "CNN" else None,
                'conv2_out_channels': CONV2_OUT_CHANNELS if MODEL_TYPE == "CNN" else None,
                'fc1_out_features': FC1_OUT_FEATURES if MODEL_TYPE == "CNN" else None,
                'fc1_out_features_mlp': FC1_OUT_FEATURES if MODEL_TYPE == "MLP" else None,
                'fc2_out_features': FC2_OUT_FEATURES if MODEL_TYPE == "MLP" else None,
                'fc3_out_features': FC3_OUT_FEATURES if MODEL_TYPE == "MLP" else None,
                'dropout_rate': DROPOUT_RATE if MODEL_TYPE == "MLP" else None,
                'target_features': TARGET_FEATURES,
                'learning_rate': LEARNING_RATE
            }
        }
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"best_{model_name}.pth")
        torch.save(checkpoint, checkpoint_path)
        best_checkpoint_path = checkpoint_path
        print(f"Epoch {epoch}: New best model saved! Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Val MAE: {avg_val_mae:.6f}")
    else:
        early_stopping_counter += 1
        print(f"Epoch {epoch}: Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Val MAE: {avg_val_mae:.6f} (patience: {early_stopping_counter}/{EARLY_STOPPING_PATIENCE})")
    
    # Early stopping check
    if early_stopping_counter >= EARLY_STOPPING_PATIENCE:
        print(f"\nEarly stopping triggered after {epoch + 1} epochs (no improvement for {EARLY_STOPPING_PATIENCE} epochs)")
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        break

# Load best model for evaluation
if best_model_state is not None:
    model.load_state_dict(best_model_state)

# Save final training history
history = {
    'train_loss': all_train_loss,
    'val_loss': all_val_loss,
    'val_mae': all_val_mae,
    'best_val_mae': best_val_mae,
    'best_val_loss': best_val_loss
}
history_path = os.path.join(CHECKPOINT_DIR, f"training_history_{model_name}.pkl")
joblib.dump(history, history_path)

model.eval()
test_losses = []
test_preds = []
test_targets = []
test_densities = []
with torch.no_grad():
    for homos, target, name, density, valid in test_dataloader:
        # Skip invalid samples
        valid_mask = valid.bool()
        if not valid_mask.any():
            continue
        homos = homos[valid_mask].to(DEVICE).float()
        target = target[valid_mask].to(DEVICE).float()
        density = density[valid_mask]
        pred = model(homos)
        loss = criterion(pred.squeeze(), target.float())
        test_losses.append(loss.item())
        test_preds.append(pred.detach().cpu())
        test_targets.append(target.detach().cpu())
        density_tensor = torch.as_tensor(density, dtype=pred.dtype).view(-1, 1)
        test_densities.append(density_tensor)

test_pred = torch.cat(test_preds, dim=0)
test_true = torch.cat(test_targets, dim=0)

# # ====== Only applied in MOF N2 dataset ======
# CM3PERCM3_TO_GL = 1.24915
# test_pred = test_pred * CM3PERCM3_TO_GL
# test_true = test_true * CM3PERCM3_TO_GL
# # ====== End of MOF N2 adjustment ======

dens_tensor = torch.cat(test_densities, dim=0)

test_pred = test_pred.view(test_pred.size(0), -1)
test_true = test_true.view(test_true.size(0), -1)
if dens_tensor.numel() != test_pred.size(0):
    raise ValueError("Density count does not match number of samples.")
dens_tensor = dens_tensor.view(test_pred.size(0), 1)
if test_pred.size(1) > 1:
    dens_tensor = dens_tensor.expand(test_pred.size(0), test_pred.size(1))

if test_pred.shape != test_true.shape:
    raise ValueError(f"Prediction and target shapes differ: {test_pred.shape} vs {test_true.shape}")

# g/L metrics
test_mae = torch.mean(torch.abs(test_pred - test_true)).item()
test_rmse = torch.sqrt(torch.mean((test_pred - test_true) ** 2)).item()
test_r2 = r2_score(test_pred.view(-1), test_true.view(-1)).item()
test_mape = torch.mean(torch.abs(test_pred - test_true) / torch.clamp(test_true.abs(), min=1e-8)).item() * 100.0

# cm³/g metrics
if hasattr(dataset, "gas_mol_mass"):
    gas_mol_mass = dataset.gas_mol_mass
else:
    gas_mol_mass = [28.0134]

gas_mass_t = torch.tensor(gas_mol_mass, device=test_pred.device).view(1, -1)
if gas_mass_t.shape[1] != test_pred.shape[1]:
     if test_pred.shape[1] == 2 and gas_mass_t.numel() == 1:
          raise RuntimeError(f"Target is 2D but gas_mol_mass is 1D ({gas_mol_mass}). Mismatch.")
     else:
          raise RuntimeError(f"Gas mass dim {gas_mass_t.shape} mismatch with output {test_pred.shape}")

CMP_PER_MOL = 22414.0
factor = CMP_PER_MOL / gas_mass_t / (dens_tensor * 1000.0)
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
