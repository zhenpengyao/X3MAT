import torch
from torch.utils.data import Dataset, DataLoader
import joblib
from torch import nn
from torch.utils.data import random_split
import torch.nn.functional as F
import os

from process_2d_hist import hist2dDataset, fourLayerMLPModel, CNNModel

# Fixed hyperparameters
MODEL_TYPE = "MLP"  # "CNN" or "MLP"
BATCH_SIZE = 64
NUM_EPOCHS = 200
# LEARNING_RATE = 0.004738226008260676
LEARNING_RATE = 0.007584968749797576
NUM_WORKERS = 0

# CNN hyperparameters
CONV1_OUT_CHANNELS = 64
CONV2_OUT_CHANNELS = 128
FC1_OUT_FEATURES = 256

# MLP hyperparameters
# FC1_FEATURES = 128
# FC2_FEATURES = 128
# FC3_FEATURES = 128
# DROPOUT_RATE = 0.07408402615184337

FC1_FEATURES = 512
FC2_FEATURES = 256
FC3_FEATURES = 128
DROPOUT_RATE = 0.07025269430332345

# Other settings
TARGET_FEATURES = 1
CHECKPOINT_DIR = "checkpoints/others/2d_mof_cc"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(42)  

# Create checkpoint directory
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Load dataset
# dataset = joblib.load("data/iza/2d_hist_dataset.per_mass.pkl")
dataset = joblib.load("data/coremof/2d_hist_dataset.cc.pkl")

# Split dataset
train_set_size = int(len(dataset) * 0.8) 
valid_set_size = len(dataset) - train_set_size 
train_set, test_set = random_split(dataset, [train_set_size, valid_set_size])

# Create dataloaders
train_dataloader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
test_dataloader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

print(f"Dataset size: {len(dataset)}")
print(f"Training set size: {train_set_size}")
print(f"Validation set size: {valid_set_size}")
print(f"Using device: {DEVICE}")

# Initialize model
if MODEL_TYPE == "CNN":
    model = CNNModel(CONV1_OUT_CHANNELS, CONV2_OUT_CHANNELS, FC1_OUT_FEATURES).to(DEVICE)
    model_name = f"cnn_conv1_{CONV1_OUT_CHANNELS}_conv2_{CONV2_OUT_CHANNELS}_fc1_{FC1_OUT_FEATURES}"
elif MODEL_TYPE == "MLP":
    model = fourLayerMLPModel(FC1_FEATURES, FC2_FEATURES, FC3_FEATURES, DROPOUT_RATE, target_features=TARGET_FEATURES).to(DEVICE)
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

# Training loop
for epoch in range(NUM_EPOCHS):
    # Training phase
    model.train()
    train_loss = []
    
    for batch_idx, (hists, target, name) in enumerate(train_dataloader):
        hists = hists.to(DEVICE).float()
        target = target.to(DEVICE).float()
        pred = model(hists)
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
        for batch_idx, (hists, target, name) in enumerate(test_dataloader):
            hists = hists.to(DEVICE).float()
            target = target.to(DEVICE).float()
            pred = model(hists)
            loss = criterion(pred.squeeze(), target.float())
            val_loss.append(loss.item())
            val_mae.append(F.l1_loss(pred.squeeze(), target.float()).item())

    # Calculate averages
    avg_train_loss = sum(train_loss) / len(train_loss)
    avg_val_loss = sum(val_loss) / len(val_loss)
    avg_val_mae = sum(val_mae) / len(val_mae)
    
    all_train_loss.append(avg_train_loss)
    all_val_loss.append(avg_val_loss)
    all_val_mae.append(avg_val_mae)
    
    # Save best model checkpoint
    if avg_val_mae < best_val_mae:
        best_val_mae = avg_val_mae
        best_val_loss = avg_val_loss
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
        print(f"Epoch {epoch}: Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Val MAE: {avg_val_mae:.6f}")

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