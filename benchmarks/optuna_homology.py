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
from process_homology import homoDataset
from sklearn.ensemble import RandomForestRegressor
import random

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)  
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class CNNModel(nn.Module): # NOT USED, accuracy is worse than MLP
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

# random forest
class RFModel: # NOT USED, accuracy is worse than MLP
    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        self.model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

class fourLayerMLPModel(nn.Module):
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

import optuna

dataset = joblib.load("data/iza/homology.per_vol.pkl")
# dataset = joblib.load("data/coremof/homology.mix.per_vol.pkl")

# Split ratios matching x3mat_pl.py
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

if len(dataset.targets.shape) == 1:
    out_size = 1
else:
    out_size = dataset.targets.shape[1]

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
train_len = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
val_len = trainval_len - train_len
generator_trainval = torch.Generator().manual_seed(1234)
train_set, val_set = random_split(
    trainval_data,
    [train_len, val_len],
    generator=generator_trainval,
)

print(len(dataset))

def objective(trial):

    print(len(dataset))
    # create dataloader
    train_dataloader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    val_dataloader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    
    f1_out_features = trial.suggest_categorical('fc1_out_features', [16, 32, 64, 128, 256])
    f2_out_features = trial.suggest_categorical('fc2_out_features', [16, 32, 64, 128, 256])
    f3_out_features = trial.suggest_categorical('fc3_out_features', [16, 32, 64, 128, 256])
    dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.4)
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-2)
    model = fourLayerMLPModel(f1_out_features, f2_out_features, f3_out_features, dropout_rate, out_size).to(device)
    
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_mae = float("inf")

    for epoch in range(200):
        model.train()
        train_loss = []
        val_loss = []
        val_loss_mae = []
        for batch_idx, (homos, target, name, density, valid) in enumerate(train_dataloader):
            # Skip invalid samples
            valid_mask = valid.bool()
            if not valid_mask.any():
                continue
            homos = homos[valid_mask].to(device).float()
            target = target[valid_mask].to(device).float()
            pred = model(homos)
            loss = criterion(pred.squeeze(), target.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())


        model.eval()
        for batch_idx, (homos, target, name, density, valid) in enumerate(val_dataloader):
            # Skip invalid samples
            valid_mask = valid.bool()
            if not valid_mask.any():
                continue
            homos = homos[valid_mask].to(device).float()
            target = target[valid_mask].to(device).float()
            pred = model(homos)
            loss = criterion(pred.squeeze(), target.float())
            val_loss.append(loss.item())
            val_loss_mae.append(torch.mean(torch.abs(pred.squeeze() - target.float())).item())

        avg_train = sum(train_loss) / len(train_loss)
        avg_val = sum(val_loss) / len(val_loss)
        avg_val_mae = sum(val_loss_mae) / len(val_loss_mae)
        print(epoch, avg_train, avg_val, avg_val_mae)
        best_val_mae = min(best_val_mae, avg_val_mae)

    return best_val_mae


study = optuna.create_study()
study.optimize(objective, n_trials=100)

# Print the result
best_params = study.best_params
best_value = study.best_value
print(f"Best parameters: {best_params}")
print(f"Best value: {best_value}")
