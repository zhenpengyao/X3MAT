import torch
from torch.utils.data import Dataset, DataLoader
import joblib
from torch import nn
from torch.utils.data import random_split
import optuna
import torch.nn.functional as F

from process_2d_hist import hist2dDataset, fourLayerMLPModel, CNNModel

torch.manual_seed(42)  
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = 'cpu'

# dataset = joblib.load("data/iza/2d_hist_dataset.std.pkl")
dataset = joblib.load("data/coremof/2d_hist_dataset.mix.cc.pkl")



train_set_size = int(len(dataset) * 0.8) 
valid_set_size = len(dataset) - train_set_size 
train_set, test_set = random_split(dataset, [train_set_size, valid_set_size])

def objective(trial):

    print(len(dataset))
    # create dataloader
    train_dataloader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    test_dataloader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
                               
    conv1_out_channels = trial.suggest_int('conv1_out_channels', 4, 256)
    conv2_out_channels = trial.suggest_int('conv2_out_channels', 4, 256)
    fc1_out_features = trial.suggest_int('fc1_out_features', 32, 1024)
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-2)

    model = CNNModel(conv1_out_channels, conv2_out_channels, fc1_out_features).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    all_test_loss = []
    all_test_loss_mae = []

    for epoch in range(50):
        model.train()
        train_loss = []
        test_loss = []
        test_loss_mae = []
        for batch_idx, (hists, target, name) in enumerate(train_dataloader):
            hists = hists.to(device).float()
            target = target.to(device).float()
            pred = model(hists)
            loss = criterion(pred.squeeze(), target.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())


        model.eval()
        test_loss = []
        for batch_idx, (hists, target, name) in enumerate(test_dataloader):
            hists = hists.to(device).float()
            target = target.to(device).float()
            pred = model(hists)
            loss = criterion(pred.squeeze(), target.float())
            test_loss.append(loss.item())
            test_loss_mae.append(F.l1_loss(pred.squeeze(), target.float()).item())

        print(epoch, sum(train_loss) / len(train_loss), sum(test_loss) / len(test_loss), sum(test_loss_mae) / len(test_loss_mae))
        all_test_loss.append(sum(test_loss) / len(test_loss))
        all_test_loss_mae.append(sum(test_loss_mae) / len(test_loss_mae))

    all_test_loss_mae.sort()

    return all_test_loss_mae[0]


def objective_MLP(trial):

    print(len(dataset))
    # create dataloader
    train_dataloader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    test_dataloader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
                               
    fc1_features = trial.suggest_categorical('fc1_out_features', [16, 32, 64, 128, 256])
    fc2_features = trial.suggest_categorical('fc2_out_features', [16, 32, 64, 128, 256])
    fc3_features = trial.suggest_categorical('fc3_out_features', [8, 16, 32, 64, 128])
    dropout_rate = trial.suggest_float('dropout_rate', 0.05, 0.2)
    
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-2)

    model = fourLayerMLPModel(fc1_features, fc2_features, fc3_features, dropout_rate, target_features=2).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    all_test_loss = []
    all_test_loss_mae = []

    for epoch in range(200):
        model.train()
        train_loss = []
        test_loss = []
        test_loss_mae = []
        for batch_idx, (hists, target, name) in enumerate(train_dataloader):
            hists = hists.to(device).float()
            target = target.to(device).float()
            pred = model(hists)
            loss = criterion(pred.squeeze(), target.float())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())


        model.eval()
        test_loss = []
        for batch_idx, (hists, target, name) in enumerate(test_dataloader):
            hists = hists.to(device).float()
            target = target.to(device).float()
            pred = model(hists)
            loss = criterion(pred.squeeze(), target.float())
            test_loss.append(loss.item())
            test_loss_mae.append(F.l1_loss(pred.squeeze(), target.float()).item())

        print(epoch, sum(train_loss) / len(train_loss), sum(test_loss) / len(test_loss), sum(test_loss_mae) / len(test_loss_mae))
        all_test_loss.append(sum(test_loss) / len(test_loss))
        all_test_loss_mae.append(sum(test_loss_mae) / len(test_loss_mae))

    all_test_loss_mae.sort()

    return all_test_loss_mae[0]


study = optuna.create_study()
study.optimize(objective_MLP, n_trials=100)

# Print the result
best_params = study.best_params
best_value = study.best_value
print(f"Best parameters: {best_params}")
print(f"Best value: {best_value}")
