
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import joblib
from torch import nn
import optuna
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error
from torch.utils.data import random_split
from torch.nn import functional as F
from process_2d_hist import hist2dDataset

# from process_engbar import engbarDataset

torch.manual_seed(42)  

           
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_layers, dropout=0.5):
        super(MLP, self).__init__()
        self.hidden_layers = nn.ModuleList()
        self.n_layers = n_layers

        # Input layer
        self.hidden_layers.append(nn.Linear(input_size, hidden_size))
        
        # Hidden layers
        for i in range(n_layers):
            self.hidden_layers.append(nn.Linear(hidden_size, hidden_size))
        
        # Output layer
        self.output_layer = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        for i in range(self.n_layers):
            x = self.hidden_layers[i](x)
            x = self.relu(x)
            if i == 0:
                x = self.dropout(x)
        
        x = self.output_layer(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = 'cpu'

dataset = joblib.load("data/iza/2d_hist_dataset.std.pkl")

# dataset = joblib.load("data/coremof/2d_hist_dataset.mix.cc.pkl")

print("dataset hist shape: ", dataset.hist[0].shape)
dataset.hist = torch.sum(torch.tensor(dataset.hist), dim=2)
print("dataset hist shape: ", dataset.hist[0].shape)
# dataset.log_target(scale=1000)
# dataset.minmax_target()
# dataset.draw_target_distribution()
# print("total size of dataset: ", len(dataset))

train_set_size = int(len(dataset) * 0.8) 
valid_set_size = len(dataset) - train_set_size 
train_set, test_set = random_split(dataset, [train_set_size, valid_set_size])

bar_number = train_set[0][0].shape[0]

def objective(trial):

    # create dataloader
    train_dataloader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    test_dataloader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    n_layers = trial.suggest_int('n_layers', 1, 5)
    hidden_size = trial.suggest_categorical('hidden_size', [16, 32, 64, 128, 256])
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-2)
    dropout = trial.suggest_float('dropout', 0.0, 0.5)

    input_size = bar_number
    output_size = 1

    model = MLP(input_size, hidden_size, output_size, n_layers, dropout).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    all_test_loss = []
    all_test_loss_mae = []

    for epoch in range(100):
        model.train()
        train_loss = []
        test_loss = []
        test_loss_mae = []
        for batch_idx, (engbar, target, name) in enumerate(train_dataloader):
            engbar = engbar.to(device).float()
            target = target.to(device).float()
            pred = model(engbar)
            loss = criterion(pred.squeeze(), target.float())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss.append(loss.item())


        model.eval()
        test_loss = []
        for batch_idx, (engbar, target, name) in enumerate(test_dataloader):
            engbar = engbar.to(device).float()
            target = target.to(device).float()
            pred = model(engbar)
            loss = criterion(pred.squeeze(), target.float())
            test_loss.append(loss.item())
            # test_loss_mae.append(torch.mean(torch.abs(pred.squeeze() - target)).item())
            test_loss_mae.append(F.l1_loss(pred, target).item())

        print(epoch, sum(train_loss) / len(train_loss), sum(test_loss) / len(test_loss), sum(test_loss_mae) / len(test_loss_mae))
        all_test_loss.append(sum(test_loss) / len(test_loss))
        all_test_loss_mae.append(sum(test_loss_mae) / len(test_loss_mae))

    all_test_loss_mae.sort()

    return all_test_loss_mae[0]


def objective_LASSO(trial):
    alpha = trial.suggest_float('alpha', 1e-5, 1, log=True)

    model = Lasso(alpha=alpha, max_iter=10000)
    
    engbar_train = train_set.dataset.eng_bars
    target_train = train_set.dataset.targets
    model.fit(engbar_train, target_train)
    
    engbar_test = test_set.dataset.eng_bars
    target_test = test_set.dataset.targets
    pred = model.predict(engbar_test)
    loss = mean_squared_error(pred, target_test)

    return loss

if __name__ == "__main__":
    study = optuna.create_study()
    study.optimize(objective, n_trials=100)

    best_params = study.best_params
    best_value = study.best_value
    print(f"Best parameters: {best_params}")
    print(f"Best value: {best_value}")
