import json
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
from torch.utils.data import Dataset
from itertools import cycle, combinations
from torch.utils.tensorboard import SummaryWriter
from torcheval.metrics.functional import r2_score


class RetNet(nn.Module):
    def __init__(self, out_channel, f1, f2, drop_rate, out_features=1 ):
        super().__init__()
        self.conv1 = nn.Sequential(
                nn.Conv3d(in_channels=1, out_channels=12, kernel_size=3, padding=1, padding_mode='circular', bias=False),
                nn.BatchNorm3d(num_features=12),
                nn.LeakyReLU(),
            )
        self.conv2 = nn.Sequential(
                nn.Conv3d(in_channels=12, out_channels=24, kernel_size=3, bias=False),
                nn.BatchNorm3d(num_features=24),
                nn.LeakyReLU(),
            )

        self.max1 = nn.MaxPool3d(kernel_size=2)

        self.conv3 = nn.Sequential(
                nn.Conv3d(in_channels=24, out_channels=32, kernel_size=2, bias=False),
                nn.BatchNorm3d(num_features=32),
                nn.LeakyReLU(),
            )

        self.max2 = nn.MaxPool3d(kernel_size=2)

        self.conv4 = nn.Sequential(
                nn.Conv3d(in_channels=32, out_channels=64, kernel_size=2, bias=False),
                nn.BatchNorm3d(num_features=64),
                nn.LeakyReLU(),
            )
        self.conv5 = nn.Sequential(
                nn.Conv3d(in_channels=64, out_channels=out_channel, kernel_size=2, bias=False),
                nn.BatchNorm3d(num_features=out_channel),
                nn.LeakyReLU(),
            )
        self.fc = nn.Sequential(
                nn.Flatten(1),
                nn.Dropout(drop_rate),
                nn.Linear(3*3*3*out_channel, f1),
                nn.BatchNorm1d(num_features=f1),
                nn.LeakyReLU(),
                nn.Linear(f1, f2),
                nn.BatchNorm1d(num_features=f2),
                nn.LeakyReLU(),
                nn.Linear(f2, out_features),
            )
    
    def forward(self, x):
         x = self.conv1(x)
         x = self.conv2(x)
         x = self.max1(x)
         x = self.conv3(x)
         x = self.max2(x)
         x = self.conv4(x)
         x = self.conv5(x)
         x = self.fc(x)
         
         return x


class LearningMethod:
    def __init__(self, network, optimizer, criterion):
        self.net = network
        self.optimizer = optimizer
        self.criterion = criterion

    def train(
            self, train_loader, val_loader,
            val_loss_freq=15, epochs=1, scheduler=None,
            metric=r2_score, device=None, tb_writer=None, verbose=True
            ):
        
        self.scheduler = scheduler
        # self.val_loss_freq = val_loss_freq
        self.train_hist = []
        self.train_metric = []
        self.val_hist = []
        self.val_metric = []
        self.writer = tb_writer
        self.train_batch_size = train_loader.batch_size
        self.val_batch_size = val_loader.batch_size
        self.epochs = epochs

        # val_loader = cycle(val_loader)

        # Training and validation phase.
        counter = 0
        best_val_mae = float('inf')
        
        for e in range(epochs):

            if verbose:
                print(f'\nEpoch: {e}')

            y_train_list = []
            y_train_hat_list = []
            y_val_hat_list = []
            y_val_list = []
            
            # Training phase.
            for i, (X_train, y_train) in enumerate(train_loader):
                self.net.train() # Set to training mode.

                # Keep track of the iteration number.
                counter += 1

                X_train, y_train = X_train.to(device), y_train.to(device)

                # Initialize zero gradients.
                self.optimizer.zero_grad()

                # Calculate train loss.
                y_train_hat = self.net(X_train)
                
                train_loss = self.criterion(input=y_train_hat, target=y_train)

                # Update the parameters.
                train_loss.backward()
                self.optimizer.step()

                y_train_hat_list.append(y_train_hat.cpu().detach())
                y_train_list.append(y_train.cpu().detach())

            # # Validation phase.
            # if (counter % val_loss_freq == 0):
            for i, (X_val, y_val) in enumerate(val_loader):

                self.net.eval() # Set to inference mode.

                X_val, y_val = X_val.to(device), y_val.to(device)

                # Calculate MAE on the whole validation set instead
                y_val_hat_list.append(self.net(X_val).cpu().detach())
                y_val_list.append(y_val.cpu().detach())

            y_val_hat_list = torch.cat(y_val_hat_list, dim=0)
            y_val_list = torch.cat(y_val_list, dim=0)
            y_train_hat_list = torch.cat(y_train_hat_list, dim=0)
            y_train_list = torch.cat(y_train_list, dim=0)

            # if the shape is (X,), unsqueeze it to (X, 1)
            if len(y_val_list.shape) == 1:
                y_val_list = y_val_list.unsqueeze(1)
            if len(y_train_list.shape) == 1:
                y_train_list = y_train_list.unsqueeze(1)

            # val_loss = self.criterion(input=y_val_hat_list.ravel(), target=y_val_list)
            val_mae_loss = torch.nn.L1Loss()(input=y_val_hat_list, target=y_val_list)

            train_metric = metric(input=y_train_hat_list, target=y_train_list)
            val_metric = metric(input=y_val_hat_list, target=y_val_list)

            # Print train and validation metric per `val_loss_freq`.
            if verbose and (counter % val_loss_freq == 0):
                print(
                        f'{f"Iteration {counter}":<20} ->',
                        f'{f"train_metric = {train_metric:.3f}":<22}',
                        f'{f"val_metric = {val_metric:.3f}":>22}'
                        f'{f"MAE = {val_mae_loss:.3f}":>22}', sep=4*' '
                        )

                # Learning rate scheduler.
                if scheduler:
                    self.scheduler.step()

            if val_mae_loss < best_val_mae:
                best_val_mae = val_mae_loss
                # print(f'Best validation MAE: {best_val_mae:.3f}')

        print('\nTraining finished!')

        return best_val_mae

    @torch.no_grad()
    def predict(self, X):
        self.net.eval()
        y_pred = self.net(X)

        return y_pred


class CustomDataset(Dataset):
    def __init__(self, X, y, transform_X=None, transform_y=None):
        self.transform_X = transform_X
        self.transform_y = transform_y
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        sample_x = torch.tensor(self.X[idx])
        sample_y = torch.tensor(self.y[idx])

        # Ensure target has shape [out_features] not scalar
        # This prevents shape mismatch in MSELoss: output [batch, 1] vs target [batch]
        if sample_y.dim() == 0:
            sample_y = sample_y.unsqueeze(0)

        if self.transform_X:
            sample_x = self.transform_X(sample_x)
        if self.transform_y:
            sample_y = self.transform_y(sample_y)

        return sample_x, sample_y
            

class Rotate90:
    def __init__(self):
        self.planes = list(combinations([1, 2, 3], 2))
        self.n_choices = len(self.planes)

    def __call__(self, sample):
        plane = self.planes[np.random.choice(self.n_choices)]
        direction = np.random.choice([-1, 1])

        return torch.rot90(sample, k=direction, dims=plane)


class Flip:
    def __call__(self, sample):
        axis = np.random.choice([1, 2, 3])

        return torch.flip(sample, [axis])


class Reflect:
    def __init__(self):
        self.planes = list(combinations([1, 2, 3], 2))
        self.n_choices = len(self.planes)

    def __call__(self, sample):
        plane = self.planes[np.random.choice(self.n_choices)]

        return torch.transpose(sample, *plane)


class Roll:
    def __call__(self, sample):
        axis = np.random.choice([1, 2, 3])
        shift = np.random.choice([1, 2, 4, 6, 10])
        direction = np.random.choice([-1, 1])

        return torch.roll(sample, shifts=shift * direction, dims=axis)


class Identity:
    def __call__(self, sample):

        return sample


@torch.no_grad()
def init_weights(m, initialization='normal', **kwargs):
    if initialization == 'normal':
        if type(m) == nn.Linear:
            m.weight = nn.init.kaiming_normal_(m.weight, **kwargs)

    elif initialization == 'uniform':
        if type(m) == nn.Linear:
            m.weight = nn.init.kaiming_uniform_(m.weight, **kwargs)


def load_data(dir_batch, path_to_csv, target_name, index_col, size=None):
    with open(f'{dir_batch}/clean_names.json', 'r') as fhand:
        names = json.load(fhand)['names']

    df = pd.read_csv(path_to_csv, index_col=index_col)

    y = df.loc[names, target_name].values.astype('float32')
    X = np.load(f'{dir_batch}/clean_voxels.npy', mmap_mode='r')

    return X[:size], y[:size]
