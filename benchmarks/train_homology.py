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

# Fixed hyperparameters
MODEL_TYPE = "MLP"  # "CNN" or "MLP"
BATCH_SIZE = 64
NUM_EPOCHS = 200
# LEARNING_RATE = 0.0014506106159168242
# LEARNING_RATE = 0.006074327379058308
LEARNING_RATE = 0.0027135325266805584
NUM_WORKERS = 2


# CNN hyperparameters
CONV1_OUT_CHANNELS = 64
CONV2_OUT_CHANNELS = 128
FC1_OUT_FEATURES = 256

# MLP hyperparameters
# FC1_OUT_FEATURES = 256
# FC2_OUT_FEATURES = 256
# FC3_OUT_FEATURES = 256
# DROPOUT_RATE = 0.1904585488864337
# TARGET_FEATURES = 1

# FC1_OUT_FEATURES = 16
# FC2_OUT_FEATURES = 256
# FC3_OUT_FEATURES = 128
# DROPOUT_RATE = 0.12653856144783693
# TARGET_FEATURES = 1

FC1_OUT_FEATURES = 256
FC2_OUT_FEATURES = 16
FC3_OUT_FEATURES = 256
DROPOUT_RATE = 0.32607256181375543
TARGET_FEATURES = 2

# Other settings
CHECKPOINT_DIR = "checkpoints/others/homology_mix_per_mass"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(42)

# Create checkpoint directory
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

class homoDataset(Dataset):
    def __init__(self, cif_paths, names, targets, supercell_size=20, normalize=False, log_scale=False):
        self.cif_paths = cif_paths
        self.targets = targets
        self.names = names
        self.supercell_size = supercell_size

    def __len__(self):
        return len(self.homos)

    def __getitem__(self, idx):
        return self.homos[idx], self.targets[idx], str(self.names[idx])
    
    def draw_target_distribution(self):
        plt.hist(self.targets, bins=100)
        plt.savefig("target_hist.png")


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
dataset = joblib.load("data/coremof/homology.mix.per_gram.pkl")

# Split dataset
train_set_size = int(len(dataset) * 0.8) 
valid_set_size = len(dataset) - train_set_size 
train_set, test_set = random_split(dataset, [train_set_size, valid_set_size])

print(f"Dataset size: {len(dataset)}")
print(f"Training set size: {train_set_size}")
print(f"Validation set size: {valid_set_size}")
print(f"Using device: {DEVICE}")

# Create dataloaders
train_dataloader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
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

# Training loop
for epoch in range(NUM_EPOCHS):
    # Training phase
    model.train()
    train_loss = []
    
    for batch_idx, (homos, target, name) in enumerate(train_dataloader):
        homos = homos.to(DEVICE).float()
        target = target.to(DEVICE).float()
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
        for batch_idx, (homos, target, name) in enumerate(test_dataloader):
            homos = homos.to(DEVICE).float()
            target = target.to(DEVICE).float()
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
