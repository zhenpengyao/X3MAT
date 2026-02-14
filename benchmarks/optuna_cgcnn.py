"""
Usage:
    python optuna_cgcnn.py ./data/coremof/cgcnn_mof_cc/
    python optuna_cgcnn.py ./data/coremof/cgcnn_mof_cc/ --resume-log cgcnn_mof_optuna.txt
"""
from __future__ import annotations

import argparse
import ast
import random
import re
import sys
import time
import warnings
from random import sample

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split, DataLoader

import optuna
from optuna.trial import TrialState

from cgcnn.data import CIFData, collate_pool
from cgcnn.model import CrystalGraphConvNet

# =============================================================================
# Configuration
# =============================================================================
# Fixed settings
EPOCHS = 200
BATCH_SIZE = 32 # For a stable training without GRAM leaking
PRINT_FREQ = 10

# Split ratios matching x3mat_pl.py
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Seed for reproducibility (matching x3mat_pl.py)
SEED = 1234

# Set all random seeds
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Simple argument parser - only data_options required
parser = argparse.ArgumentParser(description='CGCNN Hyperparameter Optimization')
parser.add_argument('data_options', metavar='DATA_ROOT', nargs=1,
                    help='Path to the dataset root directory')
parser.add_argument('--disable-cuda', action='store_true',
                    help='Disable CUDA')
parser.add_argument('--resume-log', type=str, default=None,
                    help='Path to log file from previous run to resume from')
parser.add_argument('--n-trials', type=int, default=100,
                    help='Total number of trials to run (default: 100)')

args = parser.parse_args(sys.argv[1:])

CUDA = not args.disable_cuda and torch.cuda.is_available()
DEVICE = torch.device('cuda' if CUDA else 'cpu')


# =============================================================================
# Log file parsing for resuming
# =============================================================================
# Pattern for completed trials: 
# [I 2026-01-16 20:53:35,490] Trial 46 finished with value: 36.29252459199479 and parameters: {...}.
COMPLETED_TRIAL_PATTERN = re.compile(
    r'\[I [\d\-: ,]+\] Trial (\d+) finished with value: ([\d.e\-+]+) and parameters: (\{.*?\})\.'
)

# Pattern for pruned trials:
# [I 2026-01-16 18:35:00,929] Trial 44 pruned.
PRUNED_TRIAL_PATTERN = re.compile(
    r'\[I [\d\-: ,]+\] Trial (\d+) pruned\.'
)

# Define parameter distributions (must match those in objective function)
PARAM_DISTRIBUTIONS = {
    'atom_fea_len': optuna.distributions.CategoricalDistribution([16, 32, 64, 128, 256]),
    'h_fea_len': optuna.distributions.CategoricalDistribution([16, 32, 64, 128, 256]),
    'n_conv': optuna.distributions.IntDistribution(1, 5),
    'n_h': optuna.distributions.IntDistribution(1, 3),
    'lr': optuna.distributions.FloatDistribution(1e-5, 1e-2, log=True),
    'momentum': optuna.distributions.FloatDistribution(0.5, 0.99),
    'weight_decay': optuna.distributions.FloatDistribution(0, 1e-3),
}


def parse_log_file(log_path: str) -> tuple[list[dict], int]:
    """
    Parse completed and pruned trials from a log file.
    
    Args:
        log_path: Path to the log file.
        
    Returns:
        Tuple of (completed_trials list, total_trials_count including pruned)
    """
    completed_trials = []
    pruned_trial_numbers = set()
    
    with open(log_path, 'r') as f:
        content = f.read()
    
    # Parse completed trials
    for match in COMPLETED_TRIAL_PATTERN.finditer(content):
        trial_number = int(match.group(1))
        value = float(match.group(2))
        params_str = match.group(3)
        params = ast.literal_eval(params_str)
        completed_trials.append({
            'number': trial_number,
            'value': value,
            'params': params,
        })
    
    # Parse pruned trials (just count them)
    for match in PRUNED_TRIAL_PATTERN.finditer(content):
        trial_number = int(match.group(1))
        pruned_trial_numbers.add(trial_number)
    
    # Total = completed + pruned
    total_trials = len(completed_trials) + len(pruned_trial_numbers)
    
    return completed_trials, total_trials


def add_historical_trials(study: optuna.Study, completed_trials: list[dict]) -> int:
    """
    Add historical trials to an Optuna study.
    
    Args:
        study: The Optuna study to add trials to.
        completed_trials: List of completed trial info dicts.
        
    Returns:
        The number of completed trials added.
    """
    for trial_info in completed_trials:
        trial = optuna.trial.create_trial(
            params=trial_info['params'],
            distributions=PARAM_DISTRIBUTIONS,
            values=[trial_info['value']],
            state=TrialState.COMPLETE,
        )
        study.add_trial(trial)
    
    return len(completed_trials)


# =============================================================================
# Normalizer with multi-target support
# =============================================================================
class Normalizer:
    """Normalize tensors and restore them later. Supports multi-target."""

    def __init__(self, tensor):
        """
        tensor: sample tensor to calculate mean and std.
        For multi-target, computes per-dimension statistics.
        """
        if tensor.dim() == 1:
            self.mean = torch.mean(tensor)
            self.std = torch.std(tensor)
        else:
            # Multi-target: compute per-dimension (column-wise) statistics
            self.mean = torch.mean(tensor, dim=0)
            self.std = torch.std(tensor, dim=0)
        # Avoid division by zero
        self.std = torch.where(self.std > 0, self.std, torch.ones_like(self.std))

    def norm(self, tensor):
        return (tensor - self.mean) / self.std

    def denorm(self, normed_tensor):
        return normed_tensor * self.std + self.mean

    def state_dict(self):
        return {'mean': self.mean, 'std': self.std}

    def load_state_dict(self, state_dict):
        self.mean = state_dict['mean']
        self.std = state_dict['std']


# =============================================================================
# Metrics
# =============================================================================
def mae(prediction, target):
    """Computes mean absolute error between prediction and target."""
    return torch.mean(torch.abs(target - prediction))


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# =============================================================================
# Training and Validation
# =============================================================================
def train_epoch(train_loader, model, criterion, optimizer, normalizer):
    """Train for one epoch."""
    losses = AverageMeter()
    mae_errors = AverageMeter()

    model.train()
    for input_data, target, _, _ in train_loader:
        if CUDA:
            input_var = (
                input_data[0].cuda(non_blocking=True),
                input_data[1].cuda(non_blocking=True),
                input_data[2].cuda(non_blocking=True),
                [crys_idx.cuda(non_blocking=True) for crys_idx in input_data[3]]
            )
            target_normed = normalizer.norm(target).cuda(non_blocking=True)
        else:
            input_var = input_data
            target_normed = normalizer.norm(target)

        output = model(*input_var)
        loss = criterion(output, target_normed)

        # Denormalize for MAE calculation
        output_denorm = normalizer.denorm(output.data.cpu())
        mae_error = mae(output_denorm, target)
        
        losses.update(loss.data.cpu().item(), target.size(0))
        mae_errors.update(mae_error.item(), target.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return losses.avg, mae_errors.avg


def validate(val_loader, model, criterion, normalizer):
    """Validate the model."""
    losses = AverageMeter()
    mae_errors = AverageMeter()

    model.eval()
    with torch.no_grad():
        for input_data, target, _, _ in val_loader:
            if CUDA:
                input_var = (
                    input_data[0].cuda(non_blocking=True),
                    input_data[1].cuda(non_blocking=True),
                    input_data[2].cuda(non_blocking=True),
                    [crys_idx.cuda(non_blocking=True) for crys_idx in input_data[3]]
                )
                target_normed = normalizer.norm(target).cuda(non_blocking=True)
            else:
                input_var = input_data
                target_normed = normalizer.norm(target)

            output = model(*input_var)
            loss = criterion(output, target_normed)

            output_denorm = normalizer.denorm(output.data.cpu())
            mae_error = mae(output_denorm, target)
            
            losses.update(loss.data.cpu().item(), target.size(0))
            mae_errors.update(mae_error.item(), target.size(0))

    return losses.avg, mae_errors.avg


# =============================================================================
# Main
# =============================================================================
def main():
    data_root = args.data_options[0]
    print(f"Loading dataset from: {data_root}")

    # Load dataset with fixed seed=1234 for consistent ordering
    dataset = CIFData(data_root, random_seed=SEED)
    
    # Get dataset info
    num_targets = dataset.num_targets
    structures, _, _, _ = dataset[0]
    orig_atom_fea_len = structures[0].shape[-1]
    nbr_fea_len = structures[1].shape[-1]
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Number of targets: {num_targets}")
    print(f"Original atom feature length: {orig_atom_fea_len}")
    print(f"Neighbor feature length: {nbr_fea_len}")

    def objective(trial):
        # =================================================================
        # Hyperparameters to optimize
        # =================================================================
        # Network architecture
        atom_fea_len = trial.suggest_categorical('atom_fea_len', [16, 32, 64, 128, 256])
        h_fea_len = trial.suggest_categorical('h_fea_len', [16, 32, 64, 128, 256])
        n_conv = trial.suggest_int('n_conv', 1, 5)
        n_h = trial.suggest_int('n_h', 1, 3)
        
        # Learning parameters
        lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
        momentum = trial.suggest_float('momentum', 0.5, 0.99)
        weight_decay = trial.suggest_float('weight_decay', 0, 1e-3)
        
        print(f"\n=== Trial {trial.number} ===")
        print(f"atom_fea_len={atom_fea_len}, h_fea_len={h_fea_len}, "
              f"n_conv={n_conv}, n_h={n_h}")
        print(f"lr={lr:.6f}, momentum={momentum:.3f}, weight_decay={weight_decay:.6f}")

        # =================================================================
        # Data splitting (consistent with x3mat_pl.py)
        # =================================================================
        total_size = len(dataset)
        
        # Step 1: Split test set with fixed seed=1234
        test_len = int(total_size * TEST_RATIO)
        trainval_len = total_size - test_len
        generator_test = torch.Generator().manual_seed(1234)
        trainval_data, _ = random_split(
            dataset, [trainval_len, test_len], generator=generator_test
        )
        
        # Step 2: Split train/val with seed=1234
        train_len = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
        val_len = trainval_len - train_len
        generator_trainval = torch.Generator().manual_seed(SEED)
        train_set, val_set = random_split(
            trainval_data, [train_len, val_len], generator=generator_trainval
        )

        train_loader = DataLoader(
            train_set, batch_size=BATCH_SIZE, shuffle=True,
            num_workers=0, collate_fn=collate_pool, pin_memory=False
        )
        val_loader = DataLoader(
            val_set, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=0, collate_fn=collate_pool, pin_memory=False
        )

        # =================================================================
        # Normalizer setup
        # =================================================================
        if len(dataset) < 500:
            warnings.warn('Dataset has less than 500 data points.')
            sample_data_list = [dataset[i] for i in range(len(dataset))]
        else:
            sample_data_list = [dataset[i] for i in sample(range(len(dataset)), 500)]
        _, sample_target, _, _ = collate_pool(sample_data_list)
        normalizer = Normalizer(sample_target)
        # Keep normalizer on CPU, move tensors after norm/denorm

        # =================================================================
        # Model setup
        # =================================================================
        model = CrystalGraphConvNet(
            orig_atom_fea_len=orig_atom_fea_len,
            nbr_fea_len=nbr_fea_len,
            atom_fea_len=atom_fea_len,
            n_conv=n_conv,
            h_fea_len=h_fea_len,
            n_h=n_h,
            num_targets=num_targets,
            classification=False
        )
        if CUDA:
            model.cuda()

        criterion = nn.MSELoss()
        optimizer = optim.SGD(
            model.parameters(), lr=lr,
            momentum=momentum, weight_decay=weight_decay
        )

        # =================================================================
        # Training loop
        # =================================================================
        best_val_mae = float('inf')

        for epoch in range(EPOCHS):
            train_loss, train_mae = train_epoch(
                train_loader, model, criterion, optimizer, normalizer
            )
            val_loss, val_mae = validate(
                val_loader, model, criterion, normalizer
            )

            # Check for NaN
            if val_mae != val_mae:
                print('Exit due to NaN')
                return float('inf')

            best_val_mae = min(best_val_mae, val_mae)

            if epoch % PRINT_FREQ == 0 or epoch == EPOCHS - 1:
                print(f"Epoch {epoch}: train_loss={train_loss:.4f}, "
                      f"train_mae={train_mae:.4f}, val_loss={val_loss:.4f}, "
                      f"val_mae={val_mae:.4f}, best={best_val_mae:.4f}")

            # Optuna pruning
            trial.report(val_mae, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return best_val_mae

    # Create Optuna study
    study = optuna.create_study(
        direction='minimize',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=50)
    )
    
    # Resume from log file if provided
    n_trials_total = args.n_trials
    n_completed = 0
    n_total_run = 0  # completed + pruned
    
    if args.resume_log is not None:
        print(f"\nResuming from log file: {args.resume_log}")
        completed_trials, n_total_run = parse_log_file(args.resume_log)
        n_completed = add_historical_trials(study, completed_trials)
        n_pruned = n_total_run - n_completed
        print(f"Loaded {n_completed} completed trials from log file.")
        print(f"Previously pruned trials: {n_pruned}")
        print(f"Total trials already run: {n_total_run}")
        if n_completed > 0:
            print(f"Best value so far: {study.best_value:.4f}")
            print(f"Best trial number: {study.best_trial.number}")
    
    # Use total trials run (including pruned) for remaining calculation
    n_remaining = n_trials_total - n_total_run
    
    if n_remaining <= 0:
        print(f"\nAlready ran {n_total_run} trials (target: {n_trials_total}). Nothing to do.")
    else:
        print(f"\nWill run {n_remaining} more trials (already run: {n_total_run}, total target: {n_trials_total})")
        study.optimize(objective, n_trials=n_remaining)

    # Print results
    print("\n" + "=" * 60)
    print("Optimization completed!")
    print("=" * 60)
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best value (MAE): {study.best_value:.4f}")
    print("Best parameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")


if __name__ == '__main__':
    main()
