import torch
from torch.utils.data import Dataset, DataLoader
import joblib
from torch import nn
from torch.utils.data import random_split
import torch.nn.functional as F
import os
import warnings
from pymatgen.core import Structure
from torchmetrics.functional import r2_score

from process_2d_hist import hist2dDataset, fourLayerMLPModel, CNNModel

# Fixed hyperparameters
MODEL_TYPE = "MLP"  # "CNN" or "MLP"
BATCH_SIZE = 64
NUM_EPOCHS = 1000
# LEARNING_RATE = 0.004738226008260676
# LEARNING_RATE = 0.007584968749797576
NUM_WORKERS = 0

# CNN hyperparameters
CONV1_OUT_CHANNELS = 64
CONV2_OUT_CHANNELS = 128
FC1_OUT_FEATURES = 256

# Zeolite MLP hyperparameters
# FC1_FEATURES = 128
# FC2_FEATURES = 128
# FC3_FEATURES = 16
# DROPOUT_RATE = 0.015421281846514171
# LEARNING_RATE = 0.0031233506761461725
# Best parameters: {'ener_min': -30.0, 'grad_max': 50.0, 'ener_binwid': 1.5, 'grad_binwid': 15.0, 'fc1_out_features': 128, 'fc2_out_features': 128, 'fc3_out_features': 16, 'dropout_rate': 0.015421281846514171, 'lr': 0.0031233506761461725}

# MOF MLP hyperparameters
FC1_FEATURES = 256
FC2_FEATURES = 128
FC3_FEATURES = 128
DROPOUT_RATE = 0.12328109086252662
LEARNING_RATE = 0.007065467161209467
CM3PERCM3_TO_GL = 1.24915
# Best parameters: {'ener_min': -50.0, 'grad_max': 250.0, 'ener_binwid': 3.5, 'grad_binwid': 10.0, 'fc1_out_features': 256, 'fc2_out_features': 128, 'fc3_out_features': 128, 'dropout_rate': 0.12328109086252662, 'lr': 0.007065467161209467}

# # MIX MLP hyperparameters
# FC1_FEATURES = 128
# FC2_FEATURES = 256
# FC3_FEATURES = 32
# DROPOUT_RATE = 0.04556575642243092
# LEARNING_RATE = 0.0077281703090329125
# #Best parameters: {'ener_min': -60.0, 'grad_max': 300.0, 'ener_binwid': 2.0, 'grad_binwid': 10.0, 'fc1_out_features': 128, 'fc2_out_features': 256, 'fc3_out_features': 32, 'dropout_rate': 0.04556575642243092, 'lr': 0.0077281703090329125}


# Other settings
TARGET_FEATURES = 1
CMP_PER_MOL = 22414.0  # cm^3/mol at STP
CHECKPOINT_DIR = "checkpoints/others/2d_iza"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Split ratios matching x3mat_pl.py
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Seed for reproducibility of data splits and training
SEED = 42

import random
import numpy as np
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Early stopping configuration
EARLY_STOPPING_PATIENCE = 20

print(f"Using seed: {SEED}")

# Create checkpoint directory
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Load dataset
# dataset = joblib.load("data/coremof/2d_hist_dataset.mof.for_2d.pkl")
dataset = joblib.load("data/iza/2d_hist_dataset.for_2d.pkl")

# Split dataset with 70/15/15 ratios (two-step splitting matching x3mat_pl.py)
total_size = len(dataset)

# Step 1: Split test set with fixed seed=1234
test_len = int(total_size * TEST_RATIO)
trainval_len = total_size - test_len
generator_test = torch.Generator().manual_seed(1234)
trainval_data, test_set = random_split(
    dataset, [trainval_len, test_len], generator=generator_test
)

# Step 2: Split train/val with seed
train_set_size = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
val_set_size = trainval_len - train_set_size
generator_trainval = torch.Generator().manual_seed(SEED)
train_set, val_set = random_split(
    trainval_data, [train_set_size, val_set_size], generator=generator_trainval
)

inp_size = dataset[0][0].shape[0] * dataset[0][0].shape[1]

# Create dataloaders
train_dataloader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_dataloader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_dataloader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

print(f"Dataset size: {len(dataset)}")
print(f"Training set size: {train_set_size}")
print(f"Validation set size: {val_set_size}")
print(f"Test set size: {test_len}")
print(f"Using device: {DEVICE}")

# Initialize model
if MODEL_TYPE == "CNN":
    model = CNNModel(CONV1_OUT_CHANNELS, CONV2_OUT_CHANNELS, FC1_OUT_FEATURES).to(DEVICE)
    model_name = f"cnn_conv1_{CONV1_OUT_CHANNELS}_conv2_{CONV2_OUT_CHANNELS}_fc1_{FC1_OUT_FEATURES}"
elif MODEL_TYPE == "MLP":
    model = fourLayerMLPModel(inp_size, FC1_FEATURES, FC2_FEATURES, FC3_FEATURES, DROPOUT_RATE, target_features=TARGET_FEATURES).to(DEVICE)
    model_name = f"mlp_fc1_{FC1_FEATURES}_fc2_{FC2_FEATURES}_fc3_{FC3_FEATURES}_dropout_{DROPOUT_RATE}"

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

# Early stopping variables
early_stopping_counter = 0
best_model_state = None

# Training loop
for epoch in range(NUM_EPOCHS):
    # Training phase
    model.train()
    train_loss = []
    
    for batch_idx, (hists, target, name, cif) in enumerate(train_dataloader):
        hists = hists.to(DEVICE).float()
        target = target.to(DEVICE).float()
        pred = model(hists)
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        loss = criterion(pred_flat, target_flat)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss.append(loss.item())

    # Validation phase
    model.eval()
    val_loss = []
    val_mae = []
    
    with torch.no_grad():
        for batch_idx, (hists, target, name, cif) in enumerate(val_dataloader):
            hists = hists.to(DEVICE).float()
            target = target.to(DEVICE).float()
            pred = model(hists)
            pred_flat = pred.view(pred.size(0), -1)
            target_flat = target.view(target.size(0), -1)
            loss = criterion(pred_flat, target_flat)
            val_loss.append(loss.item())
            val_mae.append(F.l1_loss(pred_flat, target_flat).item())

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
                'fc1_features': FC1_FEATURES if MODEL_TYPE == "MLP" else None,
                'fc2_features': FC2_FEATURES if MODEL_TYPE == "MLP" else None,
                'fc3_features': FC3_FEATURES if MODEL_TYPE == "MLP" else None,
                'dropout_rate': DROPOUT_RATE if MODEL_TYPE == "MLP" else None,
                'target_features': TARGET_FEATURES,
                'learning_rate': LEARNING_RATE
            }
        }
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"best_{model_name}.pth")
        torch.save(checkpoint, checkpoint_path)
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

# Test evaluation with additional metrics
model.eval()
test_losses = []
test_maes = []
all_preds = []
all_targets = []
all_densities = []
with torch.no_grad():
    for hists, target, name, cif_batch in test_dataloader:
        hists = hists.to(DEVICE).float()
        target = target.to(DEVICE).float()
        pred = model(hists)
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        loss = criterion(pred_flat, target_flat)
        test_losses.append(loss.item())
        test_maes.append(F.l1_loss(pred_flat, target_flat).item())
        all_preds.append(pred_flat.detach().cpu())
        all_targets.append(target_flat.detach().cpu())

        cif_list = cif_batch if isinstance(cif_batch, list) else [cif_batch] * pred_flat.size(0)
        densities = []
        for cif_text in cif_list:
            if cif_text is None or (isinstance(cif_text, float) and torch.isnan(torch.tensor(cif_text))):
                densities.append(float("nan"))
                continue
            try:
                structure = Structure.from_str(str(cif_text), fmt="cif")
                density_val = float(structure.density)
                if not (density_val > 0):
                    raise ValueError("non-positive density")
                densities.append(density_val)
            except Exception as exc:
                warnings.warn(f"Failed to compute density for sample in test set: {exc}")
                densities.append(float("nan"))
        all_densities.append(torch.tensor(densities, dtype=pred_flat.dtype))

preds = torch.cat(all_preds, dim=0)
targets = torch.cat(all_targets, dim=0)

# # only for MOF N2 dataset
# preds = preds * CM3PERCM3_TO_GL
# targets = targets * CM3PERCM3_TO_GL

densities = torch.cat(all_densities, dim=0) if all_densities else torch.tensor([])
diff = preds - targets
flat_diff = diff.view(-1)
test_mse = torch.mean(flat_diff ** 2)
test_rmse = torch.sqrt(test_mse)
test_mae_final = torch.mean(torch.abs(flat_diff))
test_denom = torch.clamp(targets.view(-1).abs(), min=1e-8)
test_mape = torch.mean(torch.abs(flat_diff) / test_denom) * 100.0
test_r2 = r2_score(preds.view(-1), targets.view(-1))

def _get_base_dataset(subset):
    base = subset
    while isinstance(base, torch.utils.data.Subset):
        base = base.dataset
    return base

cm3g_metrics = {}
base_dataset = _get_base_dataset(test_set)
gas_mol_mass = getattr(base_dataset, "gas_mol_mass", None)
if gas_mol_mass is not None and densities.numel() == preds.shape[0]:
    mask = torch.isfinite(densities) & (densities > 0)
    if mask.any():
        gas_mol_mass_tensor = torch.as_tensor(gas_mol_mass, dtype=preds.dtype).view(1, -1)
        preds_filtered = preds[mask]
        targets_filtered = targets[mask]
        density_filtered = densities[mask].unsqueeze(1)
        preds_cm3g = preds_filtered / (density_filtered * 1000.0) / gas_mol_mass_tensor * CMP_PER_MOL
        targets_cm3g = targets_filtered / (density_filtered * 1000.0) / gas_mol_mass_tensor * CMP_PER_MOL
        cm3_diff = preds_cm3g - targets_cm3g
        cm3_flat_diff = cm3_diff.view(-1)
        cm3_mae = torch.mean(torch.abs(cm3_flat_diff))
        cm3_rmse = torch.sqrt(torch.mean(cm3_flat_diff ** 2))
        cm3_denom = torch.clamp(targets_cm3g.view(-1).abs(), min=1e-8)
        cm3_mape = torch.mean(torch.abs(cm3_flat_diff) / cm3_denom) * 100.0
        cm3_r2 = r2_score(preds_cm3g.view(-1), targets_cm3g.view(-1))
        cm3g_metrics = {
            "mae": cm3_mae.item(),
            "rmse": cm3_rmse.item(),
            "r2": cm3_r2.item(),
            "mape": cm3_mape.item(),
        }
    else:
        warnings.warn("No valid densities available for cm^3/g conversion; skipping those metrics.")
else:
    if gas_mol_mass is None:
        warnings.warn("gas_mol_mass not provided in dataset; skipping cm^3/g metrics.")
    else:
        warnings.warn("Density information missing for some test samples; skipping cm^3/g metrics.")

print(f"\nTraining completed!")
print(f"Best validation MAE: {best_val_mae:.6f}")
print(f"Best validation loss: {best_val_loss:.6f}")
print(f"Best model saved to: {checkpoint_path}")
print(f"Training history saved to: {history_path}")
print(
    f"Test (g/L) MAE: {test_mae_final:.6f}, "
    f"RMSE: {test_rmse:.6f}, "
    f"R2: {test_r2:.6f}, "
    f"MAPE: {test_mape:.6f}%"
)
if cm3g_metrics:
    print(
        f"Test (cm3/g) MAE: {cm3g_metrics['mae']:.6f}, "
        f"RMSE: {cm3g_metrics['rmse']:.6f}, "
        f"R2: {cm3g_metrics['r2']:.6f}, "
        f"MAPE: {cm3g_metrics['mape']:.6f}%"
    )
