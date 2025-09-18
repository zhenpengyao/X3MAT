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
from sklearn.ensemble import RandomForestRegressor

torch.manual_seed(42)  
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

# random forest

class RFModel:
    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        self.model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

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

import optuna

# dataset = joblib.load("datasets/dataset_homology_zeolite.pkl")
dataset = joblib.load("data/iza/homology.std.pkl")

# dataset.draw_target_distribution()

train_set_size = int(len(dataset) * 0.8) 
valid_set_size = len(dataset) - train_set_size 
train_set, test_set = random_split(dataset, [train_set_size, valid_set_size])

print(len(dataset))

def objective(trial):

    print(len(dataset))
    # create dataloader
    train_dataloader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    test_dataloader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
                               
    # conv1_out_channels = trial.suggest_categorical('conv1_out_channels', [16, 32, 64, 128])
    # conv2_out_channels = trial.suggest_categorical('conv2_out_channels', [16, 32, 64, 128])
    # fc1_out_features = trial.suggest_categorical('fc1_out_features', [32, 64, 128, 256])
    # lr = trial.suggest_loguniform('lr', 1e-5, 1e-2)

    # model = CNNModel(conv1_out_channels, conv2_out_channels, fc1_out_features).to(device)
    
    f1_out_features = trial.suggest_categorical('fc1_out_features', [16, 32, 64, 128, 256])
    f2_out_features = trial.suggest_categorical('fc2_out_features', [16, 32, 64, 128, 256])
    f3_out_features = trial.suggest_categorical('fc3_out_features', [16, 32, 64, 128, 256])
    dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.4)
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-2)
    model = fourLayerMLPModel(f1_out_features, f2_out_features, f3_out_features, dropout_rate, 1).to(device)
    
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    all_test_loss = []
    all_test_loss_mae = []

    for epoch in range(200):
        model.train()
        train_loss = []
        test_loss = []
        test_loss_mae = []
        for batch_idx, (homos, target, name) in enumerate(train_dataloader):
            homos = homos.to(device).float()
            target = target.to(device).float()
            pred = model(homos)
            loss = criterion(pred.squeeze(), target.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())


        model.eval()
        test_loss = []
        for batch_idx, (homos, target, name) in enumerate(test_dataloader):
            homos = homos.to(device).float()
            target = target.to(device).float()
            pred = model(homos)
            loss = criterion(pred.squeeze(), target.float())
            test_loss.append(loss.item())
            test_loss_mae.append(torch.mean(torch.abs(pred.squeeze() - target.float())).item())

        print(epoch, sum(train_loss) / len(train_loss), sum(test_loss) / len(test_loss), sum(test_loss_mae) / len(test_loss_mae))
        all_test_loss.append(sum(test_loss) / len(test_loss))
        all_test_loss_mae.append(sum(test_loss_mae) / len(test_loss_mae))

    all_test_loss_mae.sort()

    return all_test_loss_mae[0]


study = optuna.create_study()
study.optimize(objective, n_trials=100)

# Print the result
best_params = study.best_params
best_value = study.best_value
print(f"Best parameters: {best_params}")
print(f"Best value: {best_value}")
