import argparse
import os
import shutil
import sys
import time
import warnings
from random import sample

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn import metrics
from torch.autograd import Variable
from torch.optim.lr_scheduler import MultiStepLR

from cgcnn.data import CIFData
from cgcnn.data import collate_pool, get_train_val_test_loader
from cgcnn.model import CrystalGraphConvNet

from torch.utils.data import random_split
from torch.utils.data import DataLoader
from torchmetrics.functional import r2_score

parser = argparse.ArgumentParser(description='Crystal Graph Convolutional Neural Networks')
parser.add_argument('data_options', metavar='OPTIONS', nargs='+',
                    help='dataset options, started with the path to root dir, '
                         'then other options')
parser.add_argument('--task', choices=['regression', 'classification'],
                    default='regression', help='complete a regression or '
                                                   'classification task (default: regression)')
parser.add_argument('--disable-cuda', action='store_true',
                    help='Disable CUDA')
parser.add_argument('-j', '--workers', default=0, type=int, metavar='N',
                    help='number of data loading workers (default: 0)')
parser.add_argument('--epochs', default=1000, type=int, metavar='N',
                    help='number of total epochs to run (default: 30)')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=32, type=int,
                    metavar='N', help='mini-batch size (default: 256)')
parser.add_argument('--lr', '--learning-rate', default=0.01, type=float,
                    metavar='LR', help='initial learning rate (default: '
                                       '0.01)')
parser.add_argument('--lr-milestones', default=[100], nargs='+', type=int,
                    metavar='N', help='milestones for scheduler (default: '
                                      '[100])')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--weight-decay', '--wd', default=0, type=float,
                    metavar='W', help='weight decay (default: 0)')
parser.add_argument('--print-freq', '-p', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('--optim', default='SGD', type=str, metavar='SGD',
                    help='choose an optimizer, SGD or Adam, (default: SGD)')
parser.add_argument('--atom-fea-len', default=64, type=int, metavar='N',
                    help='number of hidden atom features in conv layers')
parser.add_argument('--h-fea-len', default=128, type=int, metavar='N',
                    help='number of hidden features after pooling')
parser.add_argument('--n-conv', default=3, type=int, metavar='N',
                    help='number of conv layers')
parser.add_argument('--n-h', default=1, type=int, metavar='N',
                    help='number of hidden layers after pooling')

args = parser.parse_args(sys.argv[1:])

args.cuda = not args.disable_cuda and torch.cuda.is_available()

if args.task == 'regression':
    best_mae_error = 1e10
else:
    best_mae_error = 0.

# Seed for reproducibility (matching x3mat_pl.py)
SEED = 42
import random
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f'Using seed: {SEED}')

# Split ratios matching x3mat_pl.py
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Early stopping configuration
EARLY_STOPPING_PATIENCE = 20

def ensure_gas_mol_mass(dataset):
    """Ensure dataset has gas_mol_mass attribute. If not found, inject default values.
    
    Users cloning this repo should set gas_mol_mass in their own dataset class.
    """
    # CGCNN CIFData stores properties in id_prop_data list
    # Not easily attributable to the dataset class itself without modification
    # But we can patch it.
    if hasattr(dataset, "gas_mol_mass") and dataset.gas_mol_mass is not None:
        return dataset
        
    print("WARNING: 'gas_mol_mass' not found in dataset. Injecting default values.")
    print("NOTE: Set gas_mol_mass in your dataset class for custom gas compositions.")
    
    try:
        sample = dataset[0]
        # dataset[0] returns ((atom_fea, ...), target, cif_id, density)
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

def main():
    global args, best_mae_error

    # load data
    dataset = CIFData(*args.data_options, random_seed=SEED)
    dataset = ensure_gas_mol_mass(dataset)
    collate_fn = collate_pool
    
    # Two-step splitting matching x3mat_pl.py (70/15/15)
    total_size = len(dataset)
    
    # Step 1: Split test set with fixed seed=1234
    test_len = int(total_size * TEST_RATIO)
    trainval_len = total_size - test_len
    generator_test = torch.Generator().manual_seed(1234)
    trainval_data, test_set = random_split(
        dataset, [trainval_len, test_len], generator=generator_test
    )
    
    # Step 2: Split train/val with seed=1234
    train_len = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
    val_len = trainval_len - train_len
    generator_trainval = torch.Generator().manual_seed(SEED)
    train_set, val_set = random_split(
        trainval_data, [train_len, val_len], generator=generator_trainval
    )
    
    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                                shuffle=True,
                                num_workers=0,
                                # collate_fn=collate_fn, pin_memory=False, drop_last=True) # ZEOLITE
                                collate_fn=collate_fn, pin_memory=False)
    
    val_loader = DataLoader(val_set, batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=0,
                    collate_fn=collate_fn, pin_memory=False)
    
    test_loader = DataLoader(test_set, batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=0,
                    collate_fn=collate_fn, pin_memory=False)
    
    # obtain target value normalizer
    if args.task == 'classification':
        normalizer = Normalizer(torch.zeros(2))
        normalizer.load_state_dict({'mean': 0., 'std': 1.})
    else:
        if len(dataset) < 500:
            warnings.warn('Dataset has less than 500 data points. '
                          'Lower accuracy is expected. ')
            sample_data_list = [dataset[i] for i in range(len(dataset))]
        else:
            sample_data_list = [dataset[i] for i in
                                sample(range(len(dataset)), 500)]
        _, sample_target, _, _ = collate_pool(sample_data_list)
        normalizer = Normalizer(sample_target)

    # build model
    structures, _, _, _ = dataset[0]
    orig_atom_fea_len = structures[0].shape[-1]
    nbr_fea_len = structures[1].shape[-1]
    model = CrystalGraphConvNet(orig_atom_fea_len, nbr_fea_len,
                                atom_fea_len=args.atom_fea_len,
                                n_conv=args.n_conv,
                                h_fea_len=args.h_fea_len,
                                n_h=args.n_h,
                                num_targets=2, # EDIT HERE
                                classification=True if args.task ==
                                                       'classification' else False)
    if args.cuda:
        model.cuda()

    # define loss func and optimizer
    if args.task == 'classification':
        criterion = nn.NLLLoss()
    else:
        criterion = nn.MSELoss()
    if args.optim == 'SGD':
        optimizer = optim.SGD(model.parameters(), args.lr,
                              momentum=args.momentum,
                              weight_decay=args.weight_decay)
    elif args.optim == 'Adam':
        optimizer = optim.Adam(model.parameters(), args.lr,
                               weight_decay=args.weight_decay)
    else:
        raise NameError('Only SGD or Adam is allowed as --optim')

    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume)
            args.start_epoch = checkpoint['epoch']
            best_mae_error = checkpoint['best_mae_error']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            normalizer.load_state_dict(checkpoint['normalizer'])
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    scheduler = MultiStepLR(optimizer, milestones=args.lr_milestones,
                            gamma=0.1)

    # Early stopping variables
    early_stopping_counter = 0
    best_model_state = None

    for epoch in range(args.start_epoch, args.epochs):
        # train for one epoch
        train(train_loader, model, criterion, optimizer, epoch, normalizer)

        # evaluate on validation set
        mae_error = validate(val_loader, model, criterion, normalizer, gas_mol_mass=dataset.gas_mol_mass)

        if mae_error != mae_error:
            print('Exit due to NaN')
            sys.exit(1)

        scheduler.step()

        # remember the best mae_error and save checkpoint with early stopping
        if args.task == 'regression':
            is_best = mae_error < best_mae_error
            if is_best:
                best_mae_error = mae_error
                early_stopping_counter = 0
                best_model_state = model.state_dict().copy()
            else:
                early_stopping_counter += 1
        else:
            is_best = mae_error > best_mae_error
            if is_best:
                best_mae_error = mae_error
                early_stopping_counter = 0
                best_model_state = model.state_dict().copy()
            else:
                early_stopping_counter += 1
        
        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_mae_error': best_mae_error,
            'optimizer': optimizer.state_dict(),
            'normalizer': normalizer.state_dict(),
            'args': vars(args)
        }, is_best)
        
        print(f'Epoch {epoch}: MAE={mae_error:.4f}, Best={best_mae_error:.4f}, Patience={early_stopping_counter}/{EARLY_STOPPING_PATIENCE}')
        
        # Early stopping check
        if early_stopping_counter >= EARLY_STOPPING_PATIENCE:
            print(f'\nEarly stopping triggered after {epoch + 1} epochs (no improvement for {EARLY_STOPPING_PATIENCE} epochs)')
            if best_model_state is not None:
                model.load_state_dict(best_model_state)
            break

    print('Best MAE Error: {:.3f}'.format(best_mae_error))
    
    # Load best model and evaluate on test set
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    print('---------Evaluate Model on Test Set---------------')
    validate(test_loader, model, criterion, normalizer, test=True, gas_mol_mass=dataset.gas_mol_mass)


def train(train_loader, model, criterion, optimizer, epoch, normalizer):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    if args.task == 'regression':
        mae_errors = AverageMeter()
        r2_scores = AverageMeter()
    else:
        accuracies = AverageMeter()
        precisions = AverageMeter()
        recalls = AverageMeter()
        fscores = AverageMeter()
        auc_scores = AverageMeter()

    # switch to train mode
    model.train()

    end = time.time()
    for i, (input, target, _, _) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)

        if args.cuda:
            input_var = (Variable(input[0].cuda(non_blocking=True)),
                         Variable(input[1].cuda(non_blocking=True)),
                         input[2].cuda(non_blocking=True),
                         [crys_idx.cuda(non_blocking=True) for crys_idx in input[3]])
        else:
            input_var = (Variable(input[0]),
                         Variable(input[1]),
                         input[2],
                         input[3])
        # normalize target
        if args.task == 'regression':
            target_normed = normalizer.norm(target)
        else:
            target_normed = target.view(-1).long()
        if args.cuda:
            target_var = Variable(target_normed.cuda(non_blocking=True))
        else:
            target_var = Variable(target_normed)

        # compute output
        output = model(*input_var)
        loss = criterion(output, target_var)

        # measure accuracy and record loss
        if args.task == 'regression':
            # Denormalize model output for error calculations
            output_denorm = normalizer.denorm(output.data.cpu())
            mae_error = mae(output_denorm, target)
            losses.update(loss.data.cpu(), target.size(0))
            mae_errors.update(mae_error, target.size(0))

            # Compute R^2
            r2_val = r2_score(output_denorm, target)
            r2_scores.update(r2_val, target.size(0))
        else:
            accuracy, precision, recall, fscore, auc_score = \
                class_eval(output.data.cpu(), target)
            losses.update(loss.data.cpu().item(), target.size(0))
            accuracies.update(accuracy, target.size(0))
            precisions.update(precision, target.size(0))
            recalls.update(recall, target.size(0))
            fscores.update(fscore, target.size(0))
            auc_scores.update(auc_score, target.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            if args.task == 'regression':
                print(
                    f'Epoch: [{epoch}][{i}/{len(train_loader)}]\t'
                    f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                    f'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                    f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                    f'MAE {mae_errors.val:.3f} ({mae_errors.avg:.3f})\t'
                    f'R^2 {r2_scores.val:.3f} ({r2_scores.avg:.3f})'
                )
            else:
                print('Epoch: [{0}][{1}/{2}]\t'
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Accu {accu.val:.3f} ({accu.avg:.3f})\t'
                      'Precision {prec.val:.3f} ({prec.avg:.3f})\t'
                      'Recall {recall.val:.3f} ({recall.avg:.3f})\t'
                      'F1 {f1.val:.3f} ({f1.avg:.3f})\t'
                      'AUC {auc.val:.3f} ({auc.avg:.3f})'.format(
                    epoch, i, len(train_loader), batch_time=batch_time,
                    data_time=data_time, loss=losses, accu=accuracies,
                    prec=precisions, recall=recalls, f1=fscores,
                    auc=auc_scores)
                )


def validate(val_loader, model, criterion, normalizer, test=False, gas_mol_mass=None):
    batch_time = AverageMeter()
    losses = AverageMeter()
    if args.task == 'regression':
        mae_errors = AverageMeter()
    else:
        accuracies = AverageMeter()
        precisions = AverageMeter()
        recalls = AverageMeter()
        fscores = AverageMeter()
        auc_scores = AverageMeter()
    if test:
        test_targets = []
        test_preds = []
        test_cif_ids = []
        test_densities = []

    # switch to evaluate mode
    model.eval()

    end = time.time()
    for i, (input, target, batch_cif_ids, batch_densities) in enumerate(val_loader):
        if args.cuda:
            with torch.no_grad():
                input_var = (Variable(input[0].cuda(non_blocking=True)),
                             Variable(input[1].cuda(non_blocking=True)),
                             input[2].cuda(non_blocking=True),
                             [crys_idx.cuda(non_blocking=True) for crys_idx in input[3]])
        else:
            with torch.no_grad():
                input_var = (Variable(input[0]),
                             Variable(input[1]),
                             input[2],
                             input[3])
        if args.task == 'regression':
            target_normed = normalizer.norm(target)
        else:
            target_normed = target.view(-1).long()
        if args.cuda:
            with torch.no_grad():
                target_var = Variable(target_normed.cuda(non_blocking=True))
        else:
            with torch.no_grad():
                target_var = Variable(target_normed)

        # compute output
        output = model(*input_var)
        loss = criterion(output, target_var)

        # measure accuracy and record loss
        if args.task == 'regression':
            mae_error = mae(normalizer.denorm(output.data.cpu()), target)
            losses.update(loss.data.cpu().item(), target.size(0))
            mae_errors.update(mae_error, target.size(0))
            if test:
                test_pred = normalizer.denorm(output.data.cpu())
                test_target = target
                test_preds.append(test_pred)
                test_targets.append(test_target)
                test_cif_ids += batch_cif_ids
                test_densities += batch_densities
        else:
            accuracy, precision, recall, fscore, auc_score = \
                class_eval(output.data.cpu(), target)
            losses.update(loss.data.cpu().item(), target.size(0))
            accuracies.update(accuracy, target.size(0))
            precisions.update(precision, target.size(0))
            recalls.update(recall, target.size(0))
            fscores.update(fscore, target.size(0))
            auc_scores.update(auc_score, target.size(0))
            if test:
                test_pred = torch.exp(output.data.cpu())
                test_target = target
                assert test_pred.shape[1] == 2
                test_preds += test_pred[:, 1].tolist()
                test_targets += test_target.view(-1).tolist()
                test_cif_ids += batch_cif_ids

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            if args.task == 'regression':
                print('Test: [{0}/{1}]\t'
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'MAE {mae_errors.val:.3f} ({mae_errors.avg:.3f})'.format(
                    i, len(val_loader), batch_time=batch_time, loss=losses,
                    mae_errors=mae_errors))
            else:
                print('Test: [{0}/{1}]\t'
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Accu {accu.val:.3f} ({accu.avg:.3f})\t'
                      'Precision {prec.val:.3f} ({prec.avg:.3f})\t'
                      'Recall {recall.val:.3f} ({recall.avg:.3f})\t'
                      'F1 {f1.val:.3f} ({f1.avg:.3f})\t'
                      'AUC {auc.val:.3f} ({auc.avg:.3f})'.format(
                    i, len(val_loader), batch_time=batch_time, loss=losses,
                    accu=accuracies, prec=precisions, recall=recalls,
                    f1=fscores, auc=auc_scores))

    if test:
        star_label = '**'
        import csv
        
        if args.task == 'regression':
             test_preds = torch.cat(test_preds, dim=0)
             test_targets = torch.cat(test_targets, dim=0)
             
             # Metric Calculation (Strict & Vectorized)
             CMP_PER_MOL = 22414.0
             preds_t = test_preds
             targets_t = test_targets
             densities_t = torch.tensor(test_densities).view(-1, 1)

             # # ====== Only applied in MOF N2 dataset ======
             # CM3PERCM3_TO_GL = 1.24915
             # preds_t = preds_t * CM3PERCM3_TO_GL
             # targets_t = targets_t * CM3PERCM3_TO_GL
             # # ====== End of MOF N2 adjustment ======

             if preds_t.shape[0] != densities_t.shape[0]:
                  raise RuntimeError(f"Shape mismatch: Preds {preds_t.shape} vs Densities {densities_t.shape}")

             # Expand densities for multi-output
             if densities_t.shape[1] == 1 and preds_t.shape[1] > 1:
                  densities_t = densities_t.expand(preds_t.shape[0], preds_t.shape[1])

             # g/L metrics
             diff = preds_t - targets_t
             flat_diff = diff.view(-1)
             test_mae_gl = torch.mean(torch.abs(flat_diff)).item()
             test_rmse_gl = torch.sqrt(torch.mean(flat_diff ** 2)).item()
             test_r2_gl = r2_score(preds_t.view(-1), targets_t.view(-1)).item()
             test_denom = torch.clamp(targets_t.view(-1).abs(), min=1e-8)
             test_mape_gl = (torch.mean(torch.abs(flat_diff) / test_denom) * 100.0).item()

             # cm³/g metrics
             if gas_mol_mass is None:
                  gas_mol_mass = [28.0134]
             gas_mass_t = torch.tensor(gas_mol_mass).to(preds_t.device).view(1, -1)

             if preds_t.shape[1] != gas_mass_t.shape[1]:
                  if gas_mass_t.numel() == 1:
                       gas_mass_t = gas_mass_t.expand(1, preds_t.shape[1])
                  else:
                       raise RuntimeError(f"Gas mass dim {gas_mass_t.shape} mismatch with outputs {preds_t.shape}")

             factor = CMP_PER_MOL / gas_mass_t / (densities_t * 1000.0)
             preds_cm3g = preds_t * factor
             targets_cm3g = targets_t * factor
             cm3_diff = preds_cm3g - targets_cm3g
             cm3_flat_diff = cm3_diff.view(-1)
             cm3_mae = torch.mean(torch.abs(cm3_flat_diff)).item()
             cm3_rmse = torch.sqrt(torch.mean(cm3_flat_diff ** 2)).item()
             cm3_r2 = r2_score(preds_cm3g.view(-1), targets_cm3g.view(-1)).item()
             cm3_denom = torch.clamp(targets_cm3g.view(-1).abs(), min=1e-8)
             cm3_mape = (torch.mean(torch.abs(cm3_flat_diff) / cm3_denom) * 100.0).item()

             print(
                 f"Test (g/L) MAE: {test_mae_gl:.6f}, "
                 f"RMSE: {test_rmse_gl:.6f}, "
                 f"R2: {test_r2_gl:.6f}, "
                 f"MAPE: {test_mape_gl:.6f}%"
             )
             print(
                 f"Test (cm3/g) MAE: {cm3_mae:.6f}, "
                 f"RMSE: {cm3_rmse:.6f}, "
                 f"R2: {cm3_r2:.6f}, "
                 f"MAPE: {cm3_mape:.6f}%"
             )

        with open('test_results.csv', 'w') as f:
            writer = csv.writer(f)
            # Flatten only for CSV dumping compatible with previous behavior (though arguably broken for M>1)
            # We preserve behavior: first target matches first ID.
            if args.task == 'regression':
                 flat_preds = test_preds.view(-1).tolist()
                 flat_targets = test_targets.view(-1).tolist()
                 # Note: This truncation issue with zip(cif, flat) remains but is out of scope for strict metric calc.
                 for cif_id, target, pred in zip(test_cif_ids, flat_targets, flat_preds):
                    writer.writerow((cif_id, target, pred))
            else:
                 for cif_id, target, pred in zip(test_cif_ids, test_targets, test_preds):
                    writer.writerow((cif_id, target, pred))

    else:
        star_label = '*'
    if args.task == 'regression':
        print(' {star} MAE {mae_errors.avg:.3f}'.format(star=star_label,
                                                        mae_errors=mae_errors))
        return mae_errors.avg
    else:
        print(' {star} AUC {auc.avg:.3f}'.format(star=star_label,
                                                 auc=auc_scores))
        return auc_scores.avg


class Normalizer(object):
    """Normalize a Tensor and restore it later. """

    def __init__(self, tensor):
        """tensor is taken as a sample to calculate the mean and std"""
        self.mean = torch.mean(tensor)
        self.std = torch.std(tensor)

    def norm(self, tensor):
        return (tensor - self.mean) / self.std

    def denorm(self, normed_tensor):
        return normed_tensor * self.std + self.mean

    def state_dict(self):
        return {'mean': self.mean,
                'std': self.std}

    def load_state_dict(self, state_dict):
        self.mean = state_dict['mean']
        self.std = state_dict['std']


def mae(prediction, target):
    """
    Computes the mean absolute error between prediction and target

    Parameters
    ----------

    prediction: torch.Tensor (N, 1)
    target: torch.Tensor (N, 1)
    """
    return torch.mean(torch.abs(target - prediction))


def class_eval(prediction, target):
    prediction = np.exp(prediction.numpy())
    target = target.numpy()
    pred_label = np.argmax(prediction, axis=1)
    target_label = np.squeeze(target)
    if not target_label.shape:
        target_label = np.asarray([target_label])
    if prediction.shape[1] == 2:
        precision, recall, fscore, _ = metrics.precision_recall_fscore_support(
            target_label, pred_label, average='binary')
        auc_score = metrics.roc_auc_score(target_label, prediction[:, 1])
        accuracy = metrics.accuracy_score(target_label, pred_label)
    else:
        raise NotImplementedError
    return accuracy, precision, recall, fscore, auc_score


class AverageMeter(object):
    """Computes and stores the average and current value"""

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


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, 'model_best.pth.tar')


def adjust_learning_rate(optimizer, epoch, k):
    """Sets the learning rate to the initial LR decayed by 10 every k epochs"""
    assert type(k) is int
    lr = args.lr * (0.1 ** (epoch // k))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


if __name__ == '__main__':
    main()
