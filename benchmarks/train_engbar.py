import torch
from torch.utils.data import Dataset, DataLoader, Subset
import joblib
from torch import nn
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_squared_error
from torch.utils.data import random_split
from torch.nn import functional as F
import os
from process_2d_hist import hist2dDataset

# Fixed hyperparameters
MODEL_TYPE = "MLP"  # "MLP" or "LASSO"
BATCH_SIZE = 64
NUM_EPOCHS = 200
LEARNING_RATE = 0.10029706823806175
# LEARNING_RATE = 0.0006486632346201902
NUM_WORKERS = 0

# MLP hyperparameters
N_LAYERS = 5
HIDDEN_SIZE = 256
DROPOUT = 0.0008564525195233951

# N_LAYERS = 1
# HIDDEN_SIZE = 64
# DROPOUT = 0.37877236244707296


# LASSO hyperparameters
LASSO_ALPHA = 1e-3

# Other settings
OUTPUT_SIZE = 2
CHECKPOINT_DIR = "checkpoints/others/1d_mix_per_mass"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(42)

# Create checkpoint directory
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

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

# Load and preprocess dataset
dataset = joblib.load("data/coremof/2d_hist_dataset.mix.per_mass.pkl")

print("dataset hist shape: ", dataset.hist[0].shape)
dataset.hist = torch.sum(torch.tensor(dataset.hist), dim=2)
print("dataset hist shape: ", dataset.hist[0].shape)

# Split dataset
train_set_size = int(len(dataset) * 0.8) 
valid_set_size = len(dataset) - train_set_size 
train_set, test_set = random_split(dataset, [train_set_size, valid_set_size])

bar_number = train_set[0][0].shape[0]
input_size = bar_number

print(f"Dataset size: {len(dataset)}")
print(f"Training set size: {train_set_size}")
print(f"Validation set size: {valid_set_size}")
print(f"Input size: {input_size}")
print(f"Using device: {DEVICE}")

if MODEL_TYPE == "MLP":
    # Create dataloaders
    train_dataloader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    test_dataloader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # Initialize model
    model = MLP(input_size, HIDDEN_SIZE, OUTPUT_SIZE, N_LAYERS, DROPOUT).to(DEVICE)
    model_name = f"mlp_layers_{N_LAYERS}_hidden_{HIDDEN_SIZE}_dropout_{DROPOUT}"
    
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
        
        for batch_idx, (engbar, target, name) in enumerate(train_dataloader):
            engbar = engbar.to(DEVICE).float()
            target = target.to(DEVICE).float()
            pred = model(engbar)
            loss = criterion(pred.squeeze(), target.float())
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
            for batch_idx, (engbar, target, name) in enumerate(test_dataloader):
                engbar = engbar.to(DEVICE).float()
                target = target.to(DEVICE).float()
                pred = model(engbar)
                loss = criterion(pred.squeeze(), target.float())
                val_loss.append(loss.item())
                val_mae.append(F.l1_loss(pred, target).item())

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
                    'input_size': input_size,
                    'hidden_size': HIDDEN_SIZE,
                    'output_size': OUTPUT_SIZE,
                    'n_layers': N_LAYERS,
                    'dropout': DROPOUT,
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

elif MODEL_TYPE == "LASSO":
    # LASSO training
    print(f"Training LASSO with alpha={LASSO_ALPHA}")
    
    model = Lasso(alpha=LASSO_ALPHA, max_iter=10000)
    
    # Prepare training data
    engbar_train = []
    target_train = []
    for i in range(len(train_set)):
        engbar, target, name = train_set[i]
        engbar_train.append(engbar.numpy())
        target_train.append(target.numpy())
    
    engbar_train = torch.stack([torch.tensor(x) for x in engbar_train]).numpy()
    target_train = torch.stack([torch.tensor(x) for x in target_train]).numpy()
    
    # Train LASSO model
    model.fit(engbar_train, target_train)
    
    # Prepare test data
    engbar_test = []
    target_test = []
    for i in range(len(test_set)):
        engbar, target, name = test_set[i]
        engbar_test.append(engbar.numpy())
        target_test.append(target.numpy())
    
    engbar_test = torch.stack([torch.tensor(x) for x in engbar_test]).numpy()
    target_test = torch.stack([torch.tensor(x) for x in target_test]).numpy()
    
    # Evaluate model
    pred = model.predict(engbar_test)
    val_loss = mean_squared_error(pred, target_test)
    val_mae = mean_squared_error(pred, target_test, squared=False)  # RMSE as approximation
    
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
    print(f"Validation RMSE: {val_mae:.6f}")
    print(f"Model saved to: {lasso_path}")

print("Training script completed!")