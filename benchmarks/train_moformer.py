
from moformer_tokenizer.mof_tokenizer import MOFTokenizer
from moformer_model.transformer import TransformerRegressor, Transformer, regressoionHead
from moformer_model.utils import *
from datetime import datetime, timedelta
from time import time
from torch.utils.data import dataset, DataLoader

import os
import csv
import yaml
import shutil
import argparse
import sys
import time
import warnings
import numpy as np
import pandas as pd
import random
from sklearn import metrics
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.functional import r2_score
from moformer_dataset.dataset_finetune_transformer import MOF_ID_Dataset
# from dataset.dataset_finetune import collate_pool, get_train_val_test_loader
#from model.cgcnn_finetune import CrystalGraphConvNet

# Seed for reproducibility (matching x3mat_pl.py)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print("Using seed:", SEED)

# Split ratios matching x3mat_pl.py
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Early stopping configuration
EARLY_STOPPING_PATIENCE = 20

# warnings.simplefilter("ignore")
# warnings.warn("deprecated", UserWarning)
# warnings.warn("deprecated", FutureWarning)

out_dim = 2

def ensure_gas_mol_mass(dataset):
    """Ensure dataset has gas_mol_mass attribute. If not found, inject default values.
    """
    if hasattr(dataset, "gas_mol_mass") and dataset.gas_mol_mass is not None:
        return dataset
        
    print("WARNING: 'gas_mol_mass' not found in dataset. Injecting default values.")
    print("NOTE: Set gas_mol_mass in your dataset class for custom gas compositions.")
    
    try:
        sample = dataset[0]
        # MOformer returns (X, y, density) or (X, y)
        # Check index 1 (target)
        target = sample[1]
        
        dim = 1
        if isinstance(target, torch.Tensor):
            dim = target.numel()
        elif hasattr(target, "__len__"):
            dim = len(target)
        
        if dim == 1:
             dataset.gas_mol_mass = [28.0134] # N2
        elif dim == 2:
             dataset.gas_mol_mass = [44.0095, 28.0134] # CO2, N2
        else:
             print(f"WARNING: Unknown target dimension {dim}. Defaulting to N2 for all.")
             dataset.gas_mol_mass = [28.0134] * dim

    except Exception as e:
        print(f"WARNING: Failed to infer target dimension: {e}. Defaulting to N2.")
        dataset.gas_mol_mass = [28.0134]
    
    return dataset

def _save_config_file(model_checkpoints_folder):
    if not os.path.exists(model_checkpoints_folder):
        os.makedirs(model_checkpoints_folder)
        shutil.copy('./data/coremof/config_ft_transformer.yaml', os.path.join(model_checkpoints_folder, 'config_ft_transformer.yaml'))

def filter_error_mofids(mofids):

    filtered_indices = []
    for idx in range(len(mofids)):
        if "*" in mofids[idx]:
            filtered_indices.append(idx)
    return filtered_indices

class FineTune(object):
    def __init__(self, config, log_dir):
        self.config = config
        self.device = self._get_device()
        self.writer = SummaryWriter(log_dir=log_dir)

        self.random_seed = SEED

        # self.mofdata = np.load(self.config['dataset']['dataPath'], allow_pickle=True)
        with open(self.config['dataset']['dataPath']) as f:
            reader = csv.reader(f)
            self.mofdata = [row for row in reader]
        self.mofdata = np.array(self.mofdata)
        self.vocab_path = self.config['vocab_path']
        self.tokenizer = MOFTokenizer(self.vocab_path, model_max_length = 512, padding_side='right')

        
        print("Length of the dataset: ", len(self.mofdata))
        del_idx = filter_error_mofids(self.mofdata[:, 0])
        del_idx_set = set(del_idx)
        
        # Replace invalid MOF IDs with a valid dummy to prevent Tokenizer crash during Dataset init.
        # These indices are recorded in del_idx_set and will be filtered out after indices generation,
        # so this dummy data will never be used in training/validation/testing.
        if len(del_idx) > 0:
            # Find a valid example to copy
            valid_example = None
            for i in range(len(self.mofdata)):
                if i not in del_idx_set:
                    valid_example = self.mofdata[i, 0]
                    break
            
            if valid_example is None:
                # Fallback if somehow everything is invalid (unlikely)
                valid_example = "C&&pcu" 
                
            # Replace invalid entries
            for i in del_idx:
                self.mofdata[i, 0] = valid_example

        # self.mofdata = np.delete(self.mofdata, del_idx, axis=0) # Removed pre-filtering
        # print("Length of the dataset after filtering: ", len(self.mofdata))
        
        # Two-step splitting matching x3mat_pl.py (70/15/15)
        total_size = len(self.mofdata)
        
        # Step 1: Split test set with fixed seed=1234
        test_len = int(total_size * TEST_RATIO)
        trainval_len = total_size - test_len
        
        # Manual splitting to match 2d_hist logic AND allow post-filtering
        generator_test = torch.Generator().manual_seed(1234)
        indices = torch.randperm(total_size, generator=generator_test).tolist()
        
        trainval_indices = indices[:trainval_len]
        test_indices = indices[trainval_len:]
        
        self.dataset = MOF_ID_Dataset(data = self.mofdata, tokenizer = self.tokenizer, num_labels=out_dim)
        self.dataset = ensure_gas_mol_mass(self.dataset)
        
        # Step 2: Split train/val with seed=1234 (applied to trainval subset)
        train_len = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
        val_len = trainval_len - train_len
        
        generator_trainval = torch.Generator().manual_seed(SEED)
        
        # Permute the trainval_indices
        trainval_perm = torch.randperm(len(trainval_indices), generator=generator_trainval).tolist()
        
        train_indices = [trainval_indices[i] for i in trainval_perm[:train_len]]
        val_indices = [trainval_indices[i] for i in trainval_perm[train_len:]]
        
        # Step 3: Filter out error MOFs (Post-filtering)
        train_indices = [i for i in train_indices if i not in del_idx_set]
        val_indices = [i for i in val_indices if i not in del_idx_set]
        test_indices = [i for i in test_indices if i not in del_idx_set]

        print(f"Final sizes after filtering - Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")

        self.train_dataset = torch.utils.data.Subset(self.dataset, train_indices)
        self.valid_dataset = torch.utils.data.Subset(self.dataset, val_indices)
        self.test_dataset = torch.utils.data.Subset(self.dataset, test_indices)
        
        # self.train_data, self.valid_data, self.test_data = torch.utils.data.random_split(
        #     self.mofdata, [train_size, valid_size, test_size]
        # )    
        
        # self.train_dataset = MOF_ID_Dataset(data = self.train_data, tokenizer = self.tokenizer)
        # self.valid_dataset = MOF_ID_Dataset(data = self.valid_data, tokenizer = self.tokenizer)
        # self.test_dataset = MOF_ID_Dataset(data = self.test_data, tokenizer = self.tokenizer)
        
        self.train_loader = DataLoader(
        self.train_dataset, batch_size=self.config['batch_size'], num_workers=self.config['num_workers'], drop_last=False, 
        shuffle=True, pin_memory = False
        )

        self.valid_loader = DataLoader(
        self.valid_dataset, batch_size=self.config['batch_size'], num_workers=self.config['num_workers'], drop_last=False, 
        shuffle=False, pin_memory = False
        )

        self.test_loader = DataLoader(
        self.test_dataset, batch_size=self.config['batch_size'], num_workers=self.config['num_workers'], drop_last=False, 
        shuffle=False, pin_memory = False
        )

        self.criterion = nn.MSELoss()

        train_labels = [self.dataset.label[i] for i in self.train_dataset.indices]
        self.normalizer = Normalizer(torch.tensor(train_labels))
        self.best_checkpoint_path = None


    def _get_device(self):
        # device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if torch.cuda.is_available() and self.config['gpu'] != 'cpu':
            device = self.config['gpu']
            torch.cuda.set_device(device)
            self.config['cuda'] = True
        else:
            device = 'cpu'
            self.config['cuda'] = False
        print("Running on:", device)

        return device

    def train(self):
        self.transformer = Transformer(**self.config['Transformer'])
        # Load state dict
        if self.config['cuda']:
            self.transformer = self.transformer.to(self.device)

        model_transformer = self._load_pre_trained_weights(self.transformer)

        model = TransformerRegressor(transformer=model_transformer, d_model=512, out_dim=out_dim).to(self.device)
        
        if self.config['cuda']:
            model = model.to(self.device)

        #model = self._load_pre_trained_weights(model)
        #print(len(model))
        #pytorch_total_params = sum(p.numel() for p in model.parameters if p.requires_grad)
        #print(pytorch_total_params)
        layer_list = []
        for name, param in model.named_parameters():
            if 'regressionHead' in name:
                print(name, 'new layer')
                layer_list.append(name)
        params = list(map(lambda x: x[1],list(filter(lambda kv: kv[0] in layer_list, model.named_parameters()))))
        base_params = list(map(lambda x: x[1],list(filter(lambda kv: kv[0] not in layer_list, model.named_parameters()))))

        if self.config['optim']['optimizer'] == 'SGD':
            optimizer = optim.SGD(
                [{'params': base_params, 'lr': self.config['optim']['lr']*0.2}, {'params': params}],
                 self.config['optim']['init_lr'], momentum=self.config['optim']['momentum'], 
                weight_decay=eval(self.config['optim']['weight_decay'])
            )
        elif self.config['optim']['optimizer'] == 'Adam':
            optimizer = optim.Adam(
                [{'params': base_params, 'lr': self.config['optim']['init_lr']*1}, {'params': params}],
                self.config['optim']['init_lr']*200, weight_decay=eval(self.config['optim']['weight_decay'])
            )
        else:
            raise NameError('Only SGD or Adam is allowed as optimizer')        
        
        model_checkpoints_folder = os.path.join(self.writer.log_dir, 'checkpoints')

        # save config file
        _save_config_file(model_checkpoints_folder)

        n_iter = 0
        valid_n_iter = 0
        best_valid_loss = np.inf
        best_valid_mae = np.inf
        best_valid_roc_auc = 0
        best_checkpoint_path = None
        
        # Early stopping variables
        early_stopping_counter = 0
        best_model_state = None

        model.train()

        for epoch_counter in range(self.config['epochs']):
            for bn, (inputs, target, density) in enumerate(self.train_loader):
                if self.config['cuda']:
                    input_var = inputs.to(self.device)
                else:
                    input_var = inputs.to(self.device)
                
                target_normed = self.normalizer.norm(target)
                
                if self.config['cuda']:
                    target_var = Variable(target_normed.to(self.device, non_blocking=True))
                else:
                    target_var = Variable(target_normed)

                # compute output
                output = model(input_var)

                loss = self.criterion(output.view(-1), target_var.view(-1))

                if bn % self.config['log_every_n_steps'] == 0:
                    self.writer.add_scalar('train_loss', loss.item(), global_step=n_iter)
                    # self.writer.add_scalar('cosine_lr_decay', scheduler.get_last_lr()[0], global_step=n_iter)
                    print('Epoch: %d, Batch: %d, Loss:'%(epoch_counter+1, bn), loss.item())
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                n_iter += 1

            # validate the model if requested
            if epoch_counter % self.config['eval_every_n_epochs'] == 0:
                valid_loss, valid_mae = self._validate(model, self.valid_loader, epoch_counter)
                if valid_mae < best_valid_mae:
                    # save the model weights
                    best_valid_mae = valid_mae
                    early_stopping_counter = 0
                    best_model_state = model.state_dict().copy()
                    checkpoint_path = os.path.join(model_checkpoints_folder, 'model.pth')
                    torch.save(model.state_dict(), checkpoint_path)
                    best_checkpoint_path = checkpoint_path
                    self.best_checkpoint_path = checkpoint_path
                else:
                    early_stopping_counter += 1
                    print(f"Epoch {epoch_counter}: No improvement (patience: {early_stopping_counter}/{EARLY_STOPPING_PATIENCE})")

                self.writer.add_scalar('valid_loss', valid_loss, global_step=valid_n_iter)
                valid_n_iter += 1
                
                # Early stopping check
                if early_stopping_counter >= EARLY_STOPPING_PATIENCE:
                    print(f'\nEarly stopping triggered after {epoch_counter + 1} epochs (no improvement for {EARLY_STOPPING_PATIENCE} epochs)')
                    if best_model_state is not None:
                        model.load_state_dict(best_model_state)
                    break
            
        self.model = model
        print("Best validation MAE: ", best_valid_mae)
        self.best_checkpoint_path = best_checkpoint_path
           
    def _load_pre_trained_weights(self, model):
        try:
            # checkpoints_folder = os.path.join(self.config['fine_tune_from'], 'checkpoints')
            checkpoints_folder = self.config['fine_tune_from']
            load_state = torch.load(os.path.join(checkpoints_folder, 'model_transformer_3.pth'),  map_location=self.config['gpu']) 
 
            model_state = model.state_dict()

            for name, param in load_state.items():
                if name not in model_state:
                    print('NOT loaded:', name)
                    continue
                else:
                    print('loaded:', name)
                if isinstance(param, nn.parameter.Parameter):
                    # backwards compatibility for serialized parameters
                    param = param.data
                model_state[name].copy_(param)
            print("Loaded pre-trained model with success.")
        except FileNotFoundError:
            print("Pre-trained weights not found. Training from scratch.")

        return model

    def _validate(self, model, valid_loader, n_epoch):
        losses = AverageMeter()
        mae_errors = AverageMeter()

        with torch.no_grad():
            model.eval()
            for bn, (inputs, target, density) in enumerate(valid_loader):
                if self.config['cuda']:
                    input_var = inputs.to(self.device)
                else:
                    input_var = inputs.to(self.device)
                
                target_normed = self.normalizer.norm(target)
                
                if self.config['cuda']:
                    target_var = Variable(target_normed.to(self.device, non_blocking=True))
                else:
                    target_var = Variable(target_normed)

                # compute output
                output = model(input_var)
        
                loss = self.criterion(output.view(-1), target_var.view(-1))

                mae_error = mae(self.normalizer.denorm(output.data.cpu()).view(-1), target.view(-1))
                losses.update(loss.data.cpu().item(), target.size(0))
                mae_errors.update(mae_error, target.size(0))

            print('Epoch [%d] Validate: [{1}/{2}], '
                    'Loss {loss.val:.4f} ({loss.avg:.4f}), '
                    'MAE {mae_errors.val:.3f} ({mae_errors.avg:.3f})'.format(
                n_epoch+1, bn+1, len(self.valid_loader), loss=losses,
                mae_errors=mae_errors))
        
        model.train()

        print('MAE {mae_errors.avg:.3f}'.format(mae_errors=mae_errors))
        return losses.avg, mae_errors.avg

    
    def test(self):
        # test steps
        print('Test on test set')
        model_path = os.path.join(self.writer.log_dir, 'checkpoints', 'model.pth')
        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print("Loaded trained model with success.")
        else:
            print("Best checkpoint not found; using last model weights.")

        losses = AverageMeter()
        mae_errors = AverageMeter()
        
        test_targets = []
        test_preds = []
        test_densities = []

        with torch.no_grad():
            self.model.eval()
            for bn, (inputs, target, density) in enumerate(self.test_loader):

                input_var = inputs.to(self.device)
                
                target_normed = self.normalizer.norm(target)
                
                if self.config['cuda']:
                    target_var = Variable(target_normed.to(self.device, non_blocking=True))
                else:
                    target_var = Variable(target_normed)

                # compute output
                output = self.model(input_var)
        
                loss = self.criterion(output.view(-1), target_var.view(-1))

                mae_error = mae(self.normalizer.denorm(output.data.cpu()).view(-1), target.view(-1))
                losses.update(loss.data.cpu().item(), target.size(0))
                mae_errors.update(mae_error, target.size(0))
                
                test_pred = self.normalizer.denorm(output.data.cpu())
                test_target = target
                test_preds.append(test_pred)
                test_targets.append(test_target)
                test_densities.append(density)

            print('Test: [{0}/{1}], '
                    'Loss {loss.val:.4f} ({loss.avg:.4f}), '
                    'MAE {mae_errors.val:.3f} ({mae_errors.avg:.3f})'.format(
                bn, len(self.valid_loader), loss=losses,
                mae_errors=mae_errors))
            
        test_preds = torch.cat(test_preds, dim=0)
        test_targets = torch.cat(test_targets, dim=0)
        test_densities = torch.cat(test_densities, dim=0)

        with open(os.path.join(self.writer.log_dir, 'test_results.csv'), 'w') as f:
            writer = csv.writer(f)
            # Flatten for CSV writing if needed or iterate rows
            flat_preds = test_preds.view(-1).tolist()
            flat_targets = test_targets.view(-1).tolist()
            for target, pred in zip(flat_targets, flat_preds):
                writer.writerow((target, pred))
        
        self.model.train()

        print('MAE {mae_errors.avg:.3f}'.format(mae_errors=mae_errors))

        preds_tensor = test_preds  # Already tensor
        targets_tensor = test_targets  # Already tensor

        # # ====== Only applied in MOF N2 dataset ======
        # CM3PERCM3_TO_GL = 1.24915
        # preds_tensor = preds_tensor * CM3PERCM3_TO_GL
        # targets_tensor = targets_tensor * CM3PERCM3_TO_GL
        # # ====== End of MOF N2 adjustment ======

        densities_tensor = torch.tensor(test_densities, dtype=preds_tensor.dtype).view(-1, 1)

        # g/L metrics
        diff = preds_tensor - targets_tensor
        mae_val = torch.mean(torch.abs(diff))
        rmse = torch.sqrt(torch.mean(diff ** 2))
        r2_val = r2_score(preds_tensor.view(-1), targets_tensor.view(-1))
        denom = torch.clamp(targets_tensor.abs(), min=1e-8)
        mape = torch.mean(torch.abs(diff) / denom) * 100.0

        # cm³/g metrics
        CMP_PER_MOL = 22414.0
        gas_mol_mass = torch.as_tensor(self.dataset.gas_mol_mass, dtype=preds_tensor.dtype).view(1, -1)
        factor = CMP_PER_MOL / gas_mol_mass / (densities_tensor * 1000.0)
        preds_cm3g = preds_tensor * factor
        targets_cm3g = targets_tensor * factor
        cm3_diff = preds_cm3g - targets_cm3g
        cm3_flat_diff = cm3_diff.view(-1)
        cm3_mae = torch.mean(torch.abs(cm3_flat_diff))
        cm3_rmse = torch.sqrt(torch.mean(cm3_flat_diff ** 2))
        cm3_r2 = r2_score(preds_cm3g.view(-1), targets_cm3g.view(-1))
        cm3_denom = torch.clamp(targets_cm3g.view(-1).abs(), min=1e-8)
        cm3_mape = torch.mean(torch.abs(cm3_flat_diff) / cm3_denom) * 100.0

        print(
            f"Test (g/L) MAE: {mae_val.item():.6f}, "
            f"RMSE: {rmse.item():.6f}, "
            f"R2: {r2_val.item():.6f}, "
            f"MAPE: {mape.item():.6f}%"
        )
        print(
            f"Test (cm3/g) MAE: {cm3_mae.item():.6f}, "
            f"RMSE: {cm3_rmse.item():.6f}, "
            f"R2: {cm3_r2.item():.6f}, "
            f"MAPE: {cm3_mape.item():.6f}%"
        )

        return (
            losses.avg,
            mae_errors.avg,
            rmse.item(),
            r2_val.item(),
            mape.item(),
            cm3_mae.item(),
            cm3_rmse.item(),
            cm3_r2.item(),
            cm3_mape.item(),
        )


if __name__ == "__main__":
    # parser = argparse.ArgumentParser(description='Transformer finetuning')
    # parser.add_argument('--seed', default=1, type=int,
    #                     metavar='Seed', help='random seed for splitting data (default: 42)')

    # args = parser.parse_args(sys.argv[1:])

    config = yaml.load(open("data/coremof/config_ft_transformer.yaml", "r"), Loader=yaml.FullLoader)
    print(config)
    # config['dataloader']['randomSeed'] = args.seed

    # if 'hMOF' in config['dataset']['data_name']:
    #     # task_name = 'hMOF'
    #     task_name = config['dataset']['data_name']
    #     pressure = config['dataset']['data_name'].split('_')[-1]
    # if 'QMOF' in config['dataset']['data_name']:
    #     task_name = 'QMOF'
    
    task_name = "CoreMOF"

    # ftf: finetuning from
    # ptw: pre-trained with
    if config['fine_tune_from'] == 'scratch':
        ftf = 'scratch'
        ptw = 'scratch'
    else:
        ftf = config['fine_tune_from'].split('/')[-1]
        ptw = config['trained_with']

    # seed = config['dataloader']['randomSeed']

    log_dir = os.path.join(
        'training_results/finetuning/Transformer',
        'Trans_{}_{}_{}'.format(ptw,task_name,SEED)
    )

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    fine_tune = FineTune(config, log_dir)
    fine_tune.train()
    loss, metric, test_rmse, test_r2, test_mape, test_mass_mae, test_mass_rmse, test_mass_r2, test_mass_mape = fine_tune.test()

    # fn = 'Trans_{}_{}_{}.csv'.format(ftf, task_name,seed)
    fn = 'Trans_{}_{}_{}.csv'.format(ptw,task_name,SEED)
    print(fn)
    df = pd.DataFrame([[loss, metric.item()]])
    df.to_csv(
        os.path.join(log_dir, fn),
        mode='a', index=False, header=False
    )
    
