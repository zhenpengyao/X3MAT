import torch
from torch.utils.data import Dataset, DataLoader, Subset
import joblib
from torch import nn
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error
from torch.utils.data import random_split
from torch.nn import functional as F
import os
import warnings
import numpy as np
import random
from pymatgen.core import Structure
from torchmetrics.functional import r2_score
from process_2d_hist import hist2dDataset, fourLayerMLPModel

# Fixed hyperparameters
MODEL_TYPE = "MLP"  # "MLP" or "LASSO"
BATCH_SIZE = 64
NUM_EPOCHS = 1000
NUM_WORKERS = 0

# # MOF HPARAMETERS
# FC1_FEATURES = 64
# FC2_FEATURES = 256
# FC3_FEATURES = 128
# DROPOUT = 0.10924315645179286
# LEARNING_RATE = 0.006137955115139262
# # Best parameters: {'ener_min': -40.0, 'ener_binwid': 3.5, 'fc1_out_features': 64, 'fc2_out_features': 256, 'fc3_out_features': 128, 'dropout_rate': 0.10924315645179286, 'lr': 0.006137955115139262}

# # mix HPARAMETERS
# FC1_FEATURES = 128
# FC2_FEATURES = 32
# FC3_FEATURES = 256
# DROPOUT = 0.0634826492902764
# LEARNING_RATE = 0.006832053015743874
# # Best parameters: {'ener_min': -20.0, 'ener_binwid': 2.0, 'fc1_out_features': 128, 'fc2_out_features': 32, 'fc3_out_features': 256, 'dropout_rate': 0.0634826492902764, 'lr': 0.006832053015743874}


# IZA HPARAMETERS
FC1_FEATURES = 128
FC2_FEATURES = 256
FC3_FEATURES = 256
DROPOUT = 0.23681643027014182
LEARNING_RATE = 0.0016442959427028095
# Best parameters: {'ener_min': -20.0, 'ener_binwid': 2.0, 'fc1_out_features': 128, 'fc2_out_features': 256, 'fc3_out_features': 256, 'dropout_rate': 0.23681643027014182, 'lr': 0.0016442959427028095}


# LASSO hyperparameters
LASSO_ALPHA = 1e-3

# Other settings
CMP_PER_MOL = 22414.0
CHECKPOINT_DIR = "checkpoints/others/1d_iza"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Split ratios matching x3mat_pl.py
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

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

# Load and preprocess dataset
dataset = joblib.load("data/iza/2d_hist_dataset.for_1d.pkl")

print("dataset hist shape: ", dataset.hist[0].shape)
dataset.hist = torch.tensor(dataset.hist).sum(dim=2)
print("dataset hist shape: ", dataset.hist[0].shape)

# Two-step splitting matching x3mat_pl.py (70/15/15)
total_size = len(dataset)

# Step 1: Split test set with fixed seed=1234
test_len = int(total_size * TEST_RATIO)
trainval_len = total_size - test_len
generator_test = torch.Generator().manual_seed(1234)
trainval_data, test_set = random_split(
    dataset, [trainval_len, test_len], generator=generator_test
)

# Step 2: Split train/val with seed=1234
train_set_size = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
val_set_size = trainval_len - train_set_size
generator_trainval = torch.Generator().manual_seed(SEED)
train_set, val_set = random_split(
    trainval_data, [train_set_size, val_set_size], generator=generator_trainval
)

bar_number = train_set[0][0].shape[0]
input_size = bar_number
sample_target = train_set[0][1]
target_dim = sample_target.shape[-1] if hasattr(sample_target, "shape") and len(sample_target.shape) > 0 else 1
OUTPUT_SIZE = target_dim

print(f"Dataset size: {len(dataset)}")
print(f"Training set size: {train_set_size}")
print(f"Validation set size: {val_set_size}")
print(f"Test set size: {test_len}")
print(f"Input size: {input_size}")
print(f"Using device: {DEVICE}")

if MODEL_TYPE == "MLP":
    # Create dataloaders
    train_dataloader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_dataloader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    test_dataloader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # Initialize model
    model = fourLayerMLPModel(input_size, FC1_FEATURES, FC2_FEATURES, FC3_FEATURES, DROPOUT, target_features=OUTPUT_SIZE).to(DEVICE)
    model_name = f"mlp_fc1_{FC1_FEATURES}_fc2_{FC2_FEATURES}_fc3_{FC3_FEATURES}_dropout_{DROPOUT}"
    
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
        
        for batch_idx, (engbar, target, name, cif) in enumerate(train_dataloader):
            engbar = engbar.to(DEVICE).float()
            target = target.to(DEVICE).float()
            pred = model(engbar)
            pred_flat = pred.view(pred.size(0), -1)
            target_flat = target.view(target.size(0), -1)
            loss = criterion(pred_flat, target_flat)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss.append(loss.item())

        # Validation phase
        model.eval()
        val_loss = []
        val_mae = []
        
        with torch.no_grad():
            model.eval()
            for batch_idx, (engbar, target, name, cif) in enumerate(val_dataloader):
                engbar = engbar.to(DEVICE).float()
                target = target.to(DEVICE).float()
                pred = model(engbar)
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
                    'input_size': input_size,
                    'fc1_features': FC1_FEATURES,
                    'fc2_features': FC2_FEATURES,
                    'fc3_features': FC3_FEATURES,
                    'dropout': DROPOUT,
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

    print(f"\nTraining completed!")
    print(f"Best validation MAE: {best_val_mae:.6f}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best model saved to: {checkpoint_path}")
    print(f"Training history saved to: {history_path}")

    # Test evaluation with additional metrics
    model.eval()
    test_losses = []
    test_maes = []
    all_preds = []
    all_targets = []
    all_densities = []
    with torch.no_grad():
        for engbar, target, name, cif_batch in test_dataloader:
            engbar = engbar.to(DEVICE).float()
            target = target.to(DEVICE).float()
            pred = model(engbar)
            pred_flat = pred.view(pred.size(0), -1)
            target_flat = target.view(target.size(0), -1)
            loss = criterion(pred_flat, target_flat)
            test_losses.append(loss.item())
            test_maes.append(F.l1_loss(pred_flat, target_flat).item())
            all_preds.append(pred_flat.detach().cpu())
            all_targets.append(target_flat.detach().cpu())

            cif_list = cif_batch
            if not isinstance(cif_list, (list, tuple)):
                cif_list = [cif_list] * pred_flat.size(0)
            densities = []
            for cif_text in cif_list:
                if cif_text is None or (isinstance(cif_text, float) and torch.isnan(torch.tensor(cif_text))):
                    densities.append(float("nan"))
                    continue
                try:
                    structure = Structure.from_str(str(cif_text), fmt="cif")
                    density_val = float(structure.density)
                    if density_val <= 0:
                        raise ValueError("non-positive density")
                    densities.append(density_val)
                except Exception as exc:
                    warnings.warn(f"Failed to compute density for sample in test set: {exc}")
                    densities.append(float("nan"))
            all_densities.append(torch.tensor(densities, dtype=pred_flat.dtype))

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)

    # # ====== Only applied in MOF N2 dataset ======
    # CM3PERCM3_TO_GL = 1.24915
    # preds = preds * CM3PERCM3_TO_GL
    # targets = targets * CM3PERCM3_TO_GL
    # # ====== End of MOF N2 adjustment ======

    densities = torch.cat(all_densities, dim=0) if all_densities else torch.tensor([])
    
    # g/L metrics
    diff = preds - targets
    flat_diff = diff.view(-1)
    test_mae_final = torch.mean(torch.abs(flat_diff))
    test_rmse = torch.sqrt(torch.mean(flat_diff ** 2))
    test_r2 = r2_score(preds.view(-1), targets.view(-1))
    test_denom = torch.clamp(targets.view(-1).abs(), min=1e-8)
    test_mape = torch.mean(torch.abs(flat_diff) / test_denom) * 100.0

    def _get_base_dataset(subset):
        base = subset
        while isinstance(base, torch.utils.data.Subset):
            base = base.dataset
        return base

    # cm³/g metrics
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
            factor = CMP_PER_MOL / gas_mol_mass_tensor / (density_filtered * 1000.0)
            preds_cm3g = preds_filtered * factor
            targets_cm3g = targets_filtered * factor
            cm3_diff = preds_cm3g - targets_cm3g
            cm3_flat_diff = cm3_diff.view(-1)
            cm3_mae = torch.mean(torch.abs(cm3_flat_diff))
            cm3_rmse = torch.sqrt(torch.mean(cm3_flat_diff ** 2))
            cm3_r2 = r2_score(preds_cm3g.view(-1), targets_cm3g.view(-1))
            cm3_denom = torch.clamp(targets_cm3g.view(-1).abs(), min=1e-8)
            cm3_mape = torch.mean(torch.abs(cm3_flat_diff) / cm3_denom) * 100.0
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

elif MODEL_TYPE == "LASSO":
    # LASSO training
    print(f"Training LASSO with alpha={LASSO_ALPHA}")
    
    model = Lasso(alpha=LASSO_ALPHA, max_iter=10000)
    
    # Prepare training data
    def _subset_to_arrays(subset):
        feats = []
        targets = []
        cifs = []
        for i in range(len(subset)):
            engbar, target, name, cif = subset[i]
            eng_tensor = engbar if isinstance(engbar, torch.Tensor) else torch.tensor(engbar)
            tgt_tensor = target if isinstance(target, torch.Tensor) else torch.tensor(target)
            feats.append(eng_tensor.view(-1).numpy())
            targets.append(tgt_tensor.numpy())
            cifs.append(cif)
        feats = np.stack(feats)
        targets = np.stack(targets)
        return feats, targets, cifs

    engbar_train, target_train, _ = _subset_to_arrays(train_set)
    engbar_val, target_val, _ = _subset_to_arrays(val_set)
    engbar_test, target_test, test_cifs = _subset_to_arrays(test_set)
    
    # Train LASSO model
    model.fit(engbar_train, target_train)
    
    # Evaluate model on validation set
    val_pred = model.predict(engbar_val)
    val_loss = mean_squared_error(val_pred, target_val)
    val_mae = np.mean(np.abs(val_pred - target_val))
    
    # Save LASSO model
    lasso_checkpoint = {
        'model': model,
        'val_loss': val_loss,
        'val_mae': val_mae,
        'alpha': LASSO_ALPHA,
        'n_features': input_size
    }
    lasso_path = os.path.join(CHECKPOINT_DIR, f"lasso_alpha_{LASSO_ALPHA}.pkl")
    joblib.dump(lasso_checkpoint, lasso_path)
    
    print(f"LASSO training completed!")
    print(f"Validation MSE: {val_loss:.6f}")
    print(f"Validation MAE: {val_mae:.6f}")
    print(f"Model saved to: {lasso_path}")

    # Test metrics - convert to torch for consistent r2_score
    test_pred_t = torch.tensor(model.predict(engbar_test), dtype=torch.float32)
    target_test_t = torch.tensor(target_test, dtype=torch.float32)
    
    # g/L metrics
    diff = test_pred_t - target_test_t
    flat_diff = diff.view(-1)
    test_mae = torch.mean(torch.abs(flat_diff)).item()
    test_rmse = torch.sqrt(torch.mean(flat_diff ** 2)).item()
    test_r2 = r2_score(test_pred_t.view(-1), target_test_t.view(-1)).item()
    test_denom = torch.clamp(target_test_t.view(-1).abs(), min=1e-8)
    test_mape = (torch.mean(torch.abs(flat_diff) / test_denom) * 100.0).item()

    # cm³/g metrics
    base_dataset = dataset
    cm3g_metrics = {}
    gas_mol_mass = getattr(base_dataset, "gas_mol_mass", None)
    if gas_mol_mass is not None:
        densities = []
        for cif_text in test_cifs:
            if cif_text is None:
                densities.append(np.nan)
                continue
            try:
                structure = Structure.from_str(str(cif_text), fmt="cif")
                density_val = float(structure.density)
                if density_val <= 0:
                    raise ValueError("non-positive density")
                densities.append(density_val)
            except Exception as exc:
                warnings.warn(f"Failed to compute density for sample in test set: {exc}")
                densities.append(np.nan)
        densities_t = torch.tensor(densities, dtype=torch.float32).view(-1, 1)
        mask = torch.isfinite(densities_t.view(-1)) & (densities_t.view(-1) > 0)
        if mask.any():
            gas_mol_mass_t = torch.tensor(gas_mol_mass, dtype=torch.float32).view(1, -1)
            preds_filtered = test_pred_t[mask]
            targets_filtered = target_test_t[mask]
            density_filtered = densities_t[mask]
            factor = CMP_PER_MOL / gas_mol_mass_t / (density_filtered * 1000.0)
            preds_cm3g = preds_filtered * factor
            targets_cm3g = targets_filtered * factor
            cm3_diff = preds_cm3g - targets_cm3g
            cm3_flat_diff = cm3_diff.view(-1)
            cm3_mae = torch.mean(torch.abs(cm3_flat_diff)).item()
            cm3_rmse = torch.sqrt(torch.mean(cm3_flat_diff ** 2)).item()
            cm3_r2 = r2_score(preds_cm3g.view(-1), targets_cm3g.view(-1)).item()
            cm3_denom = torch.clamp(targets_cm3g.view(-1).abs(), min=1e-8)
            cm3_mape = (torch.mean(torch.abs(cm3_flat_diff) / cm3_denom) * 100.0).item()
            cm3g_metrics = {
                "mae": cm3_mae,
                "rmse": cm3_rmse,
                "r2": cm3_r2,
                "mape": cm3_mape,
            }
        else:
            warnings.warn("No valid densities available for cm^3/g conversion in LASSO evaluation.")
    else:
        warnings.warn("gas_mol_mass not provided in dataset; skipping cm^3/g metrics for LASSO.")

    print(
        f"LASSO Test (g/L) MAE: {test_mae:.6f}, "
        f"RMSE: {test_rmse:.6f}, "
        f"R2: {test_r2:.6f}, "
        f"MAPE: {test_mape:.6f}%"
    )
    if cm3g_metrics:
        print(
            f"LASSO Test (cm3/g) MAE: {cm3g_metrics['mae']:.6f}, "
            f"RMSE: {cm3g_metrics['rmse']:.6f}, "
            f"R2: {cm3g_metrics['r2']:.6f}, "
            f"MAPE: {cm3g_metrics['mape']:.6f}%"
        )

print("Training script completed!")
