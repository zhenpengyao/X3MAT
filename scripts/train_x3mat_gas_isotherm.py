
import argparse
import json
import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "42"

from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pytorch_lightning as pl
import torch
import pandas as pd

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from ase.data import atomic_numbers
from net import EquiformerV2_OC20
from pymatgen.core import Structure
from pytorch_lightning import LightningModule
from pytorch_lightning.callbacks import Callback, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torch_geometric.data import Batch, Data

import wandb
from utils import (
    find_neighbor_atoms,
    get_element_onehot,
    get_evenly_spaced_points,
    get_rattle_points,
    shrink_structure,
)

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
TRAIN_SITE_BATCH_SIZE = 128
EVAL_SITE_BATCH_SIZE = 128
DEFAULT_MIN_LR = 2e-4
DEFAULT_WARMUP_EPOCHS = 0
DEFAULT_NORM_EPOCHS = 0  # 预训练阶段使用 MinMax 归一化的 epoch 数
TEST_GAP_ANGSTROM = 1.0
inp_features_len = 79

DEFAULT_MODEL_CONFIG = {
    "num_atoms": inp_features_len,
    "bond_feat_dim": 1,
    "num_targets": 1,
    "use_pbc": False,
    "regress_forces": False,
    "otf_graph": True,
    "max_neighbors": 512, # 512
    "max_radius": 12.0,
    "max_num_elements": inp_features_len,
    "num_layers": 2,
    "sphere_channels": 8,
    "attn_hidden_channels": 4,
    "num_heads": 2,
    "attn_alpha_channels": 4,
    "attn_value_channels": 4,
    "ffn_hidden_channels": 16,
    "norm_type": "layer_norm_sh",
    "lmax_list": [3],
    "mmax_list": [1],
    "num_sphere_samples": 256,
    "edge_channels": 16,
    "use_atom_edge_embedding": True,
    "share_atom_edge_embedding": False,
    "distance_function": "gaussian",
    "num_distance_basis": 512,
    "attn_activation": "silu",
    "use_s2_act_attn": False,
    "use_attn_renorm": True,
    "ffn_activation": "silu",
    "use_gate_act": True,        
    "use_grid_mlp": False,     
    "use_sep_s2_act": False,
    "direct_ffn": True,     # 使用UMA风格的GridAtomwise FFN
    "sort_edges": True,
    "envelope_cutoff": None,
    "alpha_drop": 0.0,
    "drop_path_rate": 0.0,
    "proj_drop": 0.0,
    "weight_init": "uniform",
    "avg_degree": 5, 
    "energy_scale": 1,
    "isothermal": True,       # Explicit isothermal switch; when True, num_global_features is set to 1
    "num_global_features": 1,  # Automatically set by isothermal flag
}


class IsothermalMergedDataset(Dataset):
    def __init__(self, base_dataset, extra_targets_dict):
        """
        base_dataset: The original 1-Bar dataset (list-like or object with dict-like access).
        extra_targets_dict: {pressure_val (Bar): {mof_name: target_val}}
        """
        self.base_dataset = base_dataset
        self.samples = [] # List of (base_idx, pressure, target_tensor)
        self.groups = []  # List of MOF names for splitting
        
        print(f"[IsothermalMergedDataset] merging datasets...")

        n_base = len(base_dataset)
        
        for i in range(n_base):
            sample = base_dataset[i]
            # Handle name
            name = getattr(sample, "name", None)
            if isinstance(name, list): name = name[0]
            
            # --- 1. Add 1 Bar sample (Base) ---
            # Current y is assumed to be 1 Bar target.
            
            # Ensure target is tensor and correct shape
            current_y = sample.y.view(-1)
            # Create sample entry
            self.samples.append((i, 1.0, current_y))
            self.groups.append(name if name else f"unknown_{i}")
            
            # --- 2. Add extra pressures ---
            if name:
                for press, lookup in extra_targets_dict.items():
                    if name in lookup:
                        target_val = lookup[name]
                        # Create tensor for target
                        new_y = torch.tensor([target_val], dtype=torch.float32).view(-1)
                        if new_y.numel() != current_y.numel():
                             raise RuntimeError(
                                f"Dimension mismatch for MOF '{name}': "
                                f"Base target dim {current_y.numel()}, "
                                f"Pressure {press} target dim {new_y.numel()}."
                             )
                        
                        self.samples.append((i, press, new_y))
                        self.groups.append(name)
                        
        print(f"[IsothermalMergedDataset] Total samples: {len(self.samples)} (Base: {n_base})")

        # Copy necessary attributes from original dataset
        for attr in ['element_lists', 'radius', 'gas_mol_mass', 'element_list']:
            if hasattr(base_dataset, attr):
                setattr(self, attr, getattr(base_dataset, attr))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        base_idx, pressure, target = self.samples[idx]
        original_data = self.base_dataset[base_idx]
        
        # Clone to avoid mutating shared storage
        # deep cloning of Data ensures x, pos etc are copied.
        # However, for efficiency, if we only modify global_attr and y, we might want shallow clone?
        # PyG Data clone() is deep by default for attributes? 
        # Actually data.clone() copies tensors.
        data = original_data.clone()
        
        data.y = target
        # Inject global attribute: Pressure (Bar)
        # Shape (1, 1) to match global attribute conventions
        data.global_attr = torch.tensor([pressure], dtype=torch.float32).view(1, 1)
        return data

    def prepare_structures(self):
        if hasattr(self.base_dataset, 'prepare_structures'):
            self.base_dataset.prepare_structures()
            
    def get_structure_by_name(self, name):
        if hasattr(self.base_dataset, 'get_structure_by_name'):
             return self.base_dataset.get_structure_by_name(name)
        return None

class IsothermalDataModule(pl.LightningDataModule):
    def __init__(
        self,
        train_dataset,
        val_dataset,
        test_dataset,
        num_workers: int,
        seed: int = 42,
    ):
        super().__init__()
        self.train_data = train_dataset
        self.val_data = val_dataset
        self.test_data = test_dataset
        self.num_workers = num_workers
        self.seed = seed
        self.target_min: Optional[torch.Tensor] = None
        self.target_max: Optional[torch.Tensor] = None

    def setup(self, stage: Optional[str] = None):
         self._compute_target_stats()

    def _compute_target_stats(self):
        """Compute min/max of targets from training set for normalization."""
        if self.train_data is None:
            return

        all_targets = []
        # Iterate over train_data to get stats
        # This triggers __getitem__ which constructs Data objects.
        print("[IsothermalDataModule] Computing target stats...")
        for i in range(len(self.train_data)):
             data = self.train_data[i]
             if hasattr(data, "y"):
                all_targets.append(data.y.view(-1))

        if not all_targets:
            return

        targets = torch.cat(all_targets, dim=0)
        # Per-dimension min/max
        target_dim = all_targets[0].numel()
        if target_dim > 1:
            stacked = torch.stack([t for t in all_targets], dim=0)  # (N, D)
            self.target_min = stacked.min(dim=0).values
            self.target_max = stacked.max(dim=0).values
        else:
            self.target_min = targets.min().view(1)
            self.target_max = targets.max().view(1)

        print(f"[IsothermalDataModule] Target stats from training set:")
        print(f"  min: {self.target_min.tolist()}")
        print(f"  max: {self.target_max.tolist()}")

    def _build_loader(self, subset, shuffle: bool):
        return DataLoader(
            subset,
            batch_size=1,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=_single_sample,
        )

    def train_dataloader(self):
        return self._build_loader(self.train_data, shuffle=True)

    def val_dataloader(self):
        return self._build_loader(self.val_data, shuffle=False)

    def test_dataloader(self):
        return self._build_loader(self.test_data, shuffle=False)


def _single_sample(batch):
    if len(batch) != 1:
        raise ValueError("Loaders expect batch_size=1 for structure-level batching.")
    return batch[0]


class EquiformerEnergyModule(LightningModule):
    def __init__(
        self,
        model_config: dict,
        lr: float,
        min_lr: float,
        train_site_batch_size: int,
        eval_site_batch_size: int,
        max_epochs: int,
        gas_mol_mass,
        element_list,
        site_radius: float,
        site_max_neighbors: int,
        test_gap: float,
        warmup_epochs: int,
        dataset=None,  # Reference to dataset for get_structure_by_name
        norm_epochs: int = 0,
        target_min: Optional[torch.Tensor] = None,
        target_max: Optional[torch.Tensor] = None,
        weight_decay: float = 0,
        grad_clip_norm: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model_config", "dataset"])
        self.dataset = dataset
        self.lr = lr
        self.min_lr = min_lr
        self.max_epochs = max_epochs
        self.weight_decay = weight_decay
        self.grad_clip_norm = grad_clip_norm
        self.train_site_batch_size = train_site_batch_size
        self.eval_site_batch_size = eval_site_batch_size
        self.element_list = list(element_list) if element_list is not None else []
        self.element_to_idx = {el: i for i, el in enumerate(self.element_list)}
        self.site_radius = site_radius
        self.site_max_neighbors = site_max_neighbors
        self.test_gap = test_gap
        self.warmup_epochs = warmup_epochs
        self.norm_epochs = norm_epochs
        self.model = EquiformerV2_OC20(**model_config)
        self.criterion = nn.MSELoss()
        self.test_preds: list[torch.Tensor] = []
        self.test_targets: list[torch.Tensor] = []
        self.test_densities: list[torch.Tensor] = []
        self.test_pressures: list[torch.Tensor] = []
        self._latest_test_metrics: dict | None = None

        print(self.model)

        # MinMax normalization stats for preconditioning
        if target_min is not None:
            self.register_buffer("target_min", target_min.clone())
        else:
            self.register_buffer("target_min", torch.tensor([0.0]))
        if target_max is not None:
            self.register_buffer("target_max", target_max.clone())
        else:
            self.register_buffer("target_max", torch.tensor([1.0]))

        if gas_mol_mass is None:
            raise ValueError("gas_mol_mass must be provided for per-gram metrics.")
        gas_tensor = torch.as_tensor(gas_mol_mass, dtype=torch.float32)
        if gas_tensor.ndim == 0:
            gas_tensor = gas_tensor.view(1)
        self.gas_mol_mass = gas_tensor

    def _is_norm_phase(self) -> bool:
        """Check if we are in the normalization preconditioning phase."""
        return self.norm_epochs > 0 and self.current_epoch < self.norm_epochs

    def _normalize_target(self, target: torch.Tensor) -> torch.Tensor:
        """Apply MinMax normalization to target."""
        t_min = self.target_min.to(target.device)
        t_max = self.target_max.to(target.device)
        scale = t_max - t_min
        scale = torch.where(scale.abs() < 1e-8, torch.ones_like(scale), scale)
        return (target - t_min) / scale

    def _denormalize_pred(self, pred: torch.Tensor) -> torch.Tensor:
        """Reverse MinMax normalization on prediction."""
        t_min = self.target_min.to(pred.device)
        t_max = self.target_max.to(pred.device)
        scale = t_max - t_min
        return pred * scale + t_min

    def forward(self, batch):
        return self.model(batch)


    def _param_groups_weight_decay(self):
        decay, no_decay = [], []
        decay_names, no_decay_names = [], []
    
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
    
            lname = name.lower()
    
            # --- always no decay ---
            if name.endswith(".bias") or lname.endswith("bias"):
                no_decay.append(p); no_decay_names.append(name); continue
    
            # 1D params: safest blanket rule (norm scales, gates, etc.)
            if p.ndim == 1:
                no_decay.append(p); no_decay_names.append(name); continue
    
            # norms
            if ("norm" in lname) or ("layernorm" in lname) or ("rmsnorm" in lname):
                no_decay.append(p); no_decay_names.append(name); continue
    
            # embeddings
            if "embedding" in lname:
                no_decay.append(p); no_decay_names.append(name); continue
    
            # regression head
            if lname.startswith("energy_head.") or ".energy_head." in lname:
                no_decay.append(p); no_decay_names.append(name); continue
    
            # --- Equivariant-specific exclusions (your missing part) ---
            # gating / mixing matrices in attention
            if "alpha_dot" in lname or "lambda_mix" in lname:
                no_decay.append(p); no_decay_names.append(name); continue
    
            # SO3_LinearV2 / projection coupling weights (often sensitive)
            # (keeps proj.bias in no_decay already via bias rule)
            if ".proj." in lname:
                no_decay.append(p); no_decay_names.append(name); continue
    
            # otherwise decay
            decay.append(p); decay_names.append(name)
    
        # DEBUG
        if getattr(self, "global_rank", 0) == 0:
            print("\n[Weight Decay Debug]")
            print(f"  decay     : {len(decay)} tensors")
            print(f"  no_decay  : {len(no_decay)} tensors")
            print("\n  decay (first 50):")
            for n in sorted(decay_names)[:50]:
                print(f"    {n}")
            print("\n  no_decay (first 50):")
            for n in sorted(no_decay_names)[:50]:
                print(f"    {n}")
            print()
    
        return [
            {"params": decay, "weight_decay": float(self.weight_decay)},
            {"params": no_decay, "weight_decay": 0.0},
        ]




    def configure_optimizers(self):
        # >>> use AdamW with proper weight decay grouping
        optimizer = torch.optim.AdamW(
            self._param_groups_weight_decay(),
            lr=self.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
    
        if self.max_epochs <= 1 or self.lr <= self.min_lr:
            return optimizer
    
        start_lr = self.lr
        end_lr = self.min_lr
    
        import math
        def lr_lambda(epoch: int):
            if self.max_epochs <= 1:
                return end_lr / start_lr
            progress = min(max(epoch / (self.max_epochs - 1), 0.0), 1.0)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            scale = end_lr / start_lr + (1.0 - end_lr / start_lr) * cosine_decay
            return scale
    
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
        
    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        if getattr(self, "grad_clip_norm", 0.0) and self.grad_clip_norm > 0:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=float(self.grad_clip_norm),
                gradient_clip_algorithm="norm",
            )

    def _split_sites(self, data: Data) -> list[Data]:
        marks = data.batch_change_mark.to(self.device)
        total_atoms = data.x.shape[0]
        lengths = marks[1:] - marks[:-1]
        last_len = total_atoms - marks[-1]
        lengths = torch.cat(
            [lengths, torch.tensor([last_len], device=self.device, dtype=marks.dtype)]
        )
        atomic_numbers = torch.argmax(data.x, dim=1)
        site_graphs: list[Data] = []
        for i, start in enumerate(marks):
            end = marks[i + 1] if i < len(marks) - 1 else total_atoms
            site_graphs.append(
                Data(
                    x=data.x[start:end],
                    batch=torch.zeros(end - start, dtype=torch.long, device=self.device),
                    atomic_numbers=atomic_numbers[start:end],
                    natoms=lengths[i],
                    pos=data.pos[start:end],
                )
            )
        return site_graphs

    def _structure_from_cif(self, cif_text: str) -> Structure:
        structure = Structure.from_str(cif_text, fmt="cif")
        return shrink_structure(structure)

    def _build_sites_from_points(self, structure: Structure, points):
        neighbors_coords, neighbors_elements = find_neighbor_atoms(
            structure, points, self.site_radius
        )
        # Record total sampling points for vacuum site handling
        total_points = len(points)
        
        site_graphs: list[Data] = []
        for coords, elements in zip(neighbors_coords, neighbors_elements):
            if len(elements) < 3:
                # Skip vacuum sites (they contribute 0 to the sum)
                continue
            
            positions = np.asarray(coords, dtype=np.float64)
            if positions.ndim != 2 or positions.shape[1] != 3:
                continue
            
            x_list = []
            atomic_nums = []
            for el in elements:
                if el not in self.element_to_idx:
                    raise ValueError(f"Element {el} not in element list.")
                x_list.append(get_element_onehot(el, self.element_list))
                atomic_nums.append(self.element_to_idx[el])
            x_tensor = torch.tensor(x_list, dtype=torch.float32)
            atomic_tensor = torch.tensor(atomic_nums, dtype=torch.long)
            site_graphs.append(
                Data(
                    x=x_tensor,
                    batch=torch.zeros(len(elements), dtype=torch.long),
                    atomic_numbers=atomic_tensor,
                    natoms=torch.tensor(len(elements), dtype=torch.long),
                    pos=torch.tensor(positions, dtype=torch.float32),
                )
            )

        if not site_graphs:
            raise ValueError("No valid sites generated from CIF.")

        density = float(structure.density)
        if not (density > 0):
            raise ValueError("Computed density is non-positive.")
        # Return total_points for correct averaging (vacuum sites implicitly = 0)
        return site_graphs, density, total_points

    def _generate_sites_from_cif(self, cif_text: str, gap: float):
        structure = self._structure_from_cif(cif_text)
        points = get_evenly_spaced_points(structure, gap)
        site_graphs, density, total_points = self._build_sites_from_points(structure, points)
        return site_graphs, density, total_points

    def _generate_sites_random(self, cif_text: str, gap: int, amplitude: float):
        structure = self._structure_from_cif(cif_text)
        points = get_rattle_points(structure, gap, amplitude=gap)
        site_graphs, density, total_points = self._build_sites_from_points(structure, points)
        return site_graphs, density, total_points

    def _generate_sites_random_from_structure(self, structure: Structure, gap: float, amplitude: float):
        """Generate random sites directly from a pre-shrunk Structure (faster warmup)."""
        points = get_rattle_points(structure, gap, amplitude=gap)
        site_graphs, density, total_points = self._build_sites_from_points(structure, points)
        return site_graphs, density, total_points

    
    def _predict_single(
        self,
        sample: Data,
        chunk_size: int,
        regenerate_from_cif: bool = False,
        is_test: bool = True,
        gap: float | None = None,
    ):
        data = sample
        site_graphs: list[Data]
        density_val = None

        if regenerate_from_cif:
            if not is_test:
                # Training warmup: get structure from dataset cache by name
                structure = None
                name = getattr(sample, "name", None)
                if isinstance(name, list):
                    name = name[0] if name else None
                if name is not None and self.dataset is not None:
                    structure = self.dataset.get_structure_by_name(name)
                if structure is not None:
                    site_graphs, density_val, total_points = self._generate_sites_random_from_structure(
                        structure, self.site_radius - 2.0, self.site_radius
                    )
                else:
                    # Fallback to CIF parsing if structure not available
                    cif_text = getattr(sample, "cif", None)
                    if not cif_text:
                        raise ValueError("Sample is missing both structure and CIF data for regeneration.")
                    site_graphs, density_val, total_points = self._generate_sites_random(
                        cif_text, self.site_radius - 2.0, self.site_radius
                    )
            else:
                # Test: always use CIF for deterministic evenly-spaced sampling
                cif_text = getattr(sample, "cif", None)
                if not cif_text:
                    raise ValueError("Sample is missing CIF data for test regeneration.")
                regen_gap = gap if gap is not None else self.test_gap
                site_graphs, density_val, total_points = self._generate_sites_from_cif(
                    cif_text, regen_gap
                )
            # Use total_points (includes vacuum sites) for correct averaging
            site_len = total_points
        else:
            data = sample.to(self.device)
            site_graphs = self._split_sites(data)
            density_val = getattr(data, "density", None)
            # structure_sites_length includes vacuum sites from preprocessing
            site_len = int(getattr(data, "structure_sites_length", len(site_graphs)))

        if not site_graphs:
            raise ValueError("Sample contains no valid sites.")

        # Extract global_attr from the original sample for injection into site batches
        global_attr = getattr(sample, 'global_attr', None)

        preds: list[torch.Tensor] = []
        for start in range(0, len(site_graphs), chunk_size):
            batch_sites = Batch.from_data_list(site_graphs[start : start + chunk_size]).to(
                self.device
            )
            # Inject global_attr into site batch (structure-level attribute)
            if global_attr is not None:
                num_graphs = batch_sites.num_graphs
                batch_sites.global_attr = global_attr.expand(num_graphs, -1).to(self.device)
            chunk_preds = self.model(batch_sites)  # (num_sites_in_chunk, num_targets) or (num_sites_in_chunk,)
            # Keep original shape for multi-target support
            if chunk_preds.ndim == 1:
                chunk_preds = chunk_preds.unsqueeze(-1)  # (N,) -> (N, 1)
            preds.append(chunk_preds)

        # site_preds: (total_sites, num_targets)
        site_preds = torch.cat(preds, dim=0)
        # site_len = len(site_graphs)
        # Average over sites for each target dimension separately
        # pred: (num_targets,) - mean of all sites for each gas
        pred = site_preds.sum(dim=0) / float(site_len)
        target = sample.y.view(-1).to(self.device)

        density_tensor = None
        if density_val is not None:
            density_tensor = torch.as_tensor(
                density_val, dtype=site_preds.dtype, device=self.device
            ).view(1)

        return pred.view(-1), target, density_tensor

    def training_step(self, batch: Data, batch_idx: int):
        regenerate = self.current_epoch < self.warmup_epochs
        is_test = False
        pred, target, _ = self._predict_single(
            batch,
            self.train_site_batch_size,
            regenerate_from_cif=regenerate,
            is_test=is_test,
        )

        # Preconditioning: use normalized target during norm_epochs
        if self._is_norm_phase():
            norm_target = self._normalize_target(target)
            loss = self.criterion(pred, norm_target)
            # Compute denormalized loss for logging (not used in backward)
            with torch.no_grad():
                denorm_pred = self._denormalize_pred(pred)
                denorm_loss = self.criterion(denorm_pred, target)
            self.log(
                "train_loss",
                denorm_loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
                batch_size=1,
            )
            self.log(
                "train_norm_loss",
                loss,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
                batch_size=1,
            )
        else:
            loss = self.criterion(pred, target)
            # batch_size=1: each step processes one structure, not the number of sites
            self.log(
                "train_loss",
                loss,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
                batch_size=1,
            )
        return loss

    def on_before_optimizer_step(self, optimizer):
        """Log gradient norms for global_proj vs backbone (every step)."""
        global_proj_sq = 0.0
        backbone_sq = 0.0
        for name, p in self.named_parameters():
            if p.grad is None:
                continue
            g2 = p.grad.detach().norm(2).item() ** 2
            if "global_proj" in name:
                global_proj_sq += g2
            else:
                backbone_sq += g2
        self.log("grad_norm/global_proj", global_proj_sq ** 0.5,
                 on_step=True, on_epoch=False, prog_bar=False, logger=True)
        self.log("grad_norm/backbone", backbone_sq ** 0.5,
                 on_step=True, on_epoch=False, prog_bar=False, logger=True)

        # Also log global embedding magnitude (stored by model forward)
        if hasattr(self.model, "_last_global_emb_norm"):
            self.log("diag/global_emb_norm", self.model._last_global_emb_norm,
                     on_step=True, on_epoch=False, prog_bar=False, logger=True)

    def validation_step(self, batch: Data, batch_idx: int):
        pred, target, _ = self._predict_single(batch, self.eval_site_batch_size)

        # During norm phase, model outputs normalized predictions
        if self._is_norm_phase():
            # Denormalize prediction for real-scale metrics (used for checkpoint)
            denorm_pred = self._denormalize_pred(pred)
            loss = self.criterion(denorm_pred, target)
            mae = torch.abs(denorm_pred - target).mean()
            # Also log normalized loss for reference
            norm_target = self._normalize_target(target)
            norm_loss = self.criterion(pred, norm_target)
            self.log(
                "val_norm_loss",
                norm_loss,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=True,
                batch_size=1,
            )
        else:
            loss = self.criterion(pred, target)
            mae = torch.abs(pred - target).mean()

        # batch_size=1: each step processes one structure, not the number of sites
        self.log(
            "val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=1,
        )
        self.log(
            "val_mae",
            mae,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
            batch_size=1,
        )

    def test_step(self, batch: Data, batch_idx: int):
        pred, target, density = self._predict_single(
            batch,
            self.eval_site_batch_size,
            regenerate_from_cif=True, # for test
            gap=self.test_gap,
        )
        loss = self.criterion(pred, target)
        mae = torch.abs(pred - target).mean()
        # batch_size=1: each step processes one structure, not the number of sites
        self.log(
            "test_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=True,
            batch_size=1,
        )
        self.log(
            "test_mae",
            mae,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            sync_dist=True,
            batch_size=1,
        )

        gathered_pred = self.all_gather(pred.detach())
        gathered_target = self.all_gather(target.detach())
        gathered_density = self.all_gather(density.detach()) if density is not None else None
        # Per-sample pressure (Bar) for per-pressure metric breakdown matching
        # isotherm_parity_plot.py. Defaults to NaN when global_attr is absent.
        global_attr = getattr(batch, "global_attr", None)
        if global_attr is not None:
            pressure_tensor = global_attr.detach().reshape(-1)[:1].to(pred.device)
        else:
            pressure_tensor = torch.full((1,), float("nan"), device=pred.device)
        gathered_pressure = self.all_gather(pressure_tensor)

        if self.trainer is None or self.trainer.global_rank == 0:
            self.test_preds.append(gathered_pred.reshape(-1).cpu())
            self.test_targets.append(gathered_target.reshape(-1).cpu())
            self.test_pressures.append(gathered_pressure.reshape(-1).cpu())
            if gathered_density is not None:
                self.test_densities.append(gathered_density.reshape(-1).cpu())

    def on_test_epoch_end(self):
        if not self.test_preds or not self.test_targets:
            return

        preds = torch.cat(self.test_preds).float()
        targets = torch.cat(self.test_targets).float()
        pressures = (torch.cat(self.test_pressures).float()
                     if self.test_pressures else None)
        self.test_preds.clear()
        self.test_targets.clear()
        self.test_pressures.clear()

        diff = preds - targets
        mse = torch.mean(diff ** 2)
        rmse = torch.sqrt(mse)
        mae = torch.mean(torch.abs(diff))
        denom = torch.clamp(targets.abs(), min=1e-8)
        mape = torch.mean(torch.abs(diff) / denom) * 100.0

        ss_res = torch.sum(diff ** 2)
        ss_tot = torch.sum((targets - targets.mean()) ** 2)
        if ss_tot <= torch.finfo(ss_tot.dtype).eps:
            r2 = torch.tensor(1.0 if ss_res <= torch.finfo(ss_res.dtype).eps else 0.0)
        else:
            r2 = 1 - ss_res / ss_tot

        metrics = {
            "test_rmse": rmse,
            "test_r2": r2,
            "test_mape": mape,
            "test_mae_epoch": mae,
        }
        for name, value in metrics.items():
            self.log(name, value, prog_bar=False, sync_dist=False, batch_size=1)

        cm3_metrics = self._compute_cm3_metrics(preds, targets)
        for key, value in cm3_metrics.items():
            self.log(key, value, prog_bar=False, sync_dist=False, batch_size=1)
        if cm3_metrics:
            metrics.update(cm3_metrics)

        # Mirror isotherm_parity_plot.py: print overall + per-pressure metrics
        # on uptake predictions (clamped to >=0 to match the parity script).
        self._print_parity_style_metrics(preds, targets, pressures, metrics)

        latest: dict[str, float] = {}
        callback_metrics = getattr(self.trainer, "callback_metrics", {}) if self.trainer else {}
        for base_key in ("test_loss", "test_mae"):
            tensor = callback_metrics.get(base_key)
            if tensor is not None:
                latest[base_key] = self._to_float(tensor)
        for key, value in metrics.items():
            latest[key] = self._to_float(value)
        self._latest_test_metrics = latest

    def _compute_cm3_metrics(self, preds: torch.Tensor, targets: torch.Tensor) -> dict:
        densities = torch.cat(self.test_densities).float() if self.test_densities else None
        self.test_densities.clear()
        if densities is None or densities.numel() == 0:
            return {}
        if self.gas_mol_mass is None:
            return {}

        num_samples = densities.shape[0]
        total = preds.numel()
        if num_samples == 0 or total % num_samples != 0:
            return {}

        target_dim = total // num_samples
        preds_mat = preds.view(num_samples, target_dim)
        targets_mat = targets.view(num_samples, target_dim)
        mask = torch.isfinite(densities) & (densities > 0)
        if not mask.any():
            return {}

        densities = densities[mask].unsqueeze(1).to(preds_mat.device)
        preds_mat = preds_mat[mask]
        targets_mat = targets_mat[mask]

        gas = self.gas_mol_mass.to(preds_mat.device)
        if gas.ndim == 0:
            gas = gas.view(1, 1)
        elif gas.ndim == 1:
            gas = gas.view(1, -1)
        if gas.shape[1] == 1 and target_dim > 1:
            gas = gas.expand(1, target_dim)
        if gas.shape[1] != target_dim:
            return {}

        preds_cm3g = preds_mat / (densities * 1000.0)
        targets_cm3g = targets_mat / (densities * 1000.0)
        preds_cm3g = preds_cm3g / gas * 22414.0
        targets_cm3g = targets_cm3g / gas * 22414.0
        diff = preds_cm3g - targets_cm3g
        flat = diff.view(-1)
        if flat.numel() == 0:
            return {}

        mae = torch.mean(torch.abs(flat))
        rmse = torch.sqrt(torch.mean(flat ** 2))
        denom = torch.clamp(targets_cm3g.view(-1).abs(), min=1e-8)
        mape = torch.mean(torch.abs(flat) / denom) * 100.0
        ss_res = torch.sum(flat ** 2)
        ss_tot = torch.sum((targets_cm3g.view(-1) - targets_cm3g.view(-1).mean()) ** 2)
        if ss_tot <= torch.finfo(ss_tot.dtype).eps:
            r2 = torch.tensor(1.0 if ss_res <= torch.finfo(ss_res.dtype).eps else 0.0, device=flat.device)
        else:
            r2 = 1 - ss_res / ss_tot
        return {
            "test_cm3g_mae": mae,
            "test_cm3g_rmse": rmse,
            "test_cm3g_mape": mape,
            "test_cm3g_r2": r2,
        }

    @staticmethod
    def _to_float(value):
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu())
        return float(value)

    def _print_parity_style_metrics(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        pressures: Optional[torch.Tensor],
        overall_metrics: dict,
    ) -> None:
        """Print overall + per-pressure metrics in the same format as
        ``scripts/isotherm_parity_plot.py`` so that the training output has a
        directly comparable summary table. Predictions are clamped to >=0 to
        mirror the parity script's ``y_pred_clamp``.

        Also logs per-pressure scalars under keys ``test_p{pressure_bar}_{metric}``
        so they're picked up by Lightning loggers (e.g. wandb).
        """
        if (self.trainer is not None) and (not self.trainer.is_global_zero):
            return

        preds_np = preds.detach().cpu().numpy().reshape(-1)
        targets_np = targets.detach().cpu().numpy().reshape(-1)
        preds_clamp = np.clip(preds_np, 0.0, None)

        def _compute(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
            n = int(y_true.size)
            if n == 0:
                return {"n": 0, "MAE": float("nan"), "RMSE": float("nan"),
                        "R2": float("nan"), "MAPE": float("nan")}
            diff = y_pred - y_true
            mae = float(np.mean(np.abs(diff)))
            rmse = float(np.sqrt(np.mean(diff ** 2)))
            if n > 1:
                ss_res = float(np.sum(diff ** 2))
                ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
                r2 = float("nan") if ss_tot <= 1e-30 else 1.0 - ss_res / ss_tot
            else:
                r2 = float("nan")
            nonzero = np.abs(y_true) > 1e-8
            if nonzero.any():
                mape = float(
                    np.mean(np.abs(diff[nonzero]) / np.abs(y_true[nonzero])) * 100.0
                )
            else:
                mape = float("nan")
            return {"n": n, "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}

        overall = _compute(targets_np, preds_clamp)

        print("\n=== [test] Overall (clamped pred>=0) ===")
        for k in ("n", "MAE", "RMSE", "R2", "MAPE"):
            print(f"  {k}: {overall[k]}")

        if pressures is None or pressures.numel() != preds_np.size:
            print("[test] (per-pressure metrics skipped: no global_attr available)")
            return

        pressures_np = pressures.detach().cpu().numpy().reshape(-1)
        finite_mask = np.isfinite(pressures_np)
        if not finite_mask.any():
            print("[test] (per-pressure metrics skipped: all pressures NaN)")
            return

        # Group with rounding to avoid float-equality issues.
        rounded = np.round(pressures_np[finite_mask], 8)
        unique_p = sorted(set(rounded.tolist()))
        per_p_summary: dict[float, dict] = {}
        for p in unique_p:
            mask = finite_mask & (np.round(pressures_np, 8) == p)
            m = _compute(targets_np[mask], preds_clamp[mask])
            per_p_summary[p] = m
            print(f"\n=== [test] Pressure {p:g} Bar (n={m['n']}) ===")
            for k in ("n", "MAE", "RMSE", "R2", "MAPE"):
                print(f"  {k}: {m[k]}")
            # Also log per-pressure scalars (sanitized key)
            tag = f"{p:g}".replace(".", "p").replace("-", "neg")
            for k in ("MAE", "RMSE", "R2", "MAPE"):
                v = m[k]
                if v is None or (isinstance(v, float) and not np.isfinite(v)):
                    continue
                self.log(f"test_p{tag}_{k.lower()}", float(v),
                         prog_bar=False, sync_dist=False, batch_size=1)

        # Compact one-line summary for grep-friendly log scraping.
        print("\n[test][summary] overall: "
              f"MAE={overall['MAE']:.4g} RMSE={overall['RMSE']:.4g} "
              f"R2={overall['R2']:.4f} MAPE={overall['MAPE']:.3g}% n={overall['n']}")
        for p, m in per_p_summary.items():
            print(f"[test][summary] P={p:g}Bar: "
                  f"MAE={m['MAE']:.4g} RMSE={m['RMSE']:.4g} "
                  f"R2={m['R2']:.4f} MAPE={m['MAPE']:.3g}% n={m['n']}")

        # Stash for downstream consumers (e.g. WandbCallback / external scripts)
        self._latest_per_pressure_metrics = per_p_summary


class WandbCallback(Callback):
    def __init__(self, project_name: str, config: dict, checkpoint_dir: Path):
        super().__init__()
        self.project_name = project_name
        self.config = config
        self.checkpoint_dir = checkpoint_dir
        self._initialized = False

    def setup(self, trainer, pl_module, stage: str):
        if stage != "fit":
            return
        if not trainer.is_global_zero:
            return

        wandb.init(
            project=self.project_name,
            reinit=True,
            config=self.config,
            anonymous="must",
        )
        self._initialized = True
        print(f"[wandb] Run name: {wandb.run.name}")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        with open(self.checkpoint_dir / "config.json", "w") as f:
            json.dump(self.config, f, indent=4)

    def on_validation_epoch_end(self, trainer, pl_module):
        if not self._initialized:
            return

        metrics = trainer.callback_metrics
        epoch = trainer.current_epoch
        # Check if in normalization phase
        is_norm_phase = (
            hasattr(pl_module, "norm_epochs")
            and pl_module.norm_epochs > 0
            and epoch < pl_module.norm_epochs
        )
        log_payload = {
            "Epoch": epoch,
            "Train_Loss": float(metrics.get("train_loss", torch.tensor(float("nan")))),
            "Val_Loss": float(metrics.get("val_loss", torch.tensor(float("nan")))),
            "Val_MAE": float(metrics.get("val_mae", torch.tensor(float("nan")))),
            "Is_Norm_Phase": int(is_norm_phase),
        }
        # Add norm-phase specific metrics if available
        if "train_norm_loss" in metrics:
            log_payload["Train_Norm_Loss"] = float(metrics.get("train_norm_loss"))
        if "val_norm_loss" in metrics:
            log_payload["Val_Norm_Loss"] = float(metrics.get("val_norm_loss"))
        # Add gradient / embedding diagnostics (epoch-level averages from step logs)
        for key in ["grad_norm/global_proj", "grad_norm/backbone", "diag/global_emb_norm"]:
            val = metrics.get(key)
            if val is not None:
                log_payload[key] = float(val)

        wandb.log(log_payload)
        print(log_payload)


    def teardown(self, trainer, pl_module, stage: str):
        if self._initialized and stage == "fit":
            wandb.finish()
            self._initialized = False


def _prepare_model_config(dataset, base_config: dict):
    model_config = dict(base_config)
    target_dim = 1
    if len(dataset) == 0:
        raise ValueError("Loaded dataset is empty.")
    first_sample = dataset[0]
    print(first_sample.y)
    if hasattr(first_sample, "y"):
        target_dim = int(first_sample.y.numel())
    model_config["num_targets"] = target_dim
    return model_config, target_dim


def _build_run_name(env_key: str = "X3MAT_WANDB_RUN_NAME") -> str:
    run_name = os.environ.get(env_key)
    if run_name:
        return run_name
    run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
    os.environ[env_key] = run_name
    return run_name

def _extract_best_from_checkpoint(ckpt_path: Path) -> Optional[Path]:
    """Try to read the best checkpoint path stored inside a lightning checkpoint."""
    try:
        content = torch.load(ckpt_path, map_location="cpu")
    except Exception as exc:
        print(f"[checkpoint] Failed to read {ckpt_path} for best path: {exc}")
        return None

    callbacks_state = content.get("callbacks", {})
    if not isinstance(callbacks_state, dict):
        return None
    for state in callbacks_state.values():
        if isinstance(state, dict):
            best_model_path = state.get("best_model_path")
            if best_model_path:
                return Path(best_model_path)
    return None


def _find_best_checkpoint_path(base_path: Path) -> Path:
    """
    Resolve a checkpoint path to load.
    - If a file path is given, return it directly.
    - If a directory is given, try to find the best checkpoint saved there.
    """
    if base_path.is_file():
        return base_path
    if not base_path.is_dir():
        raise FileNotFoundError(f"No checkpoint found at {base_path}")

    last_ckpt = base_path / "last.ckpt"
    if last_ckpt.exists():
        best_from_last = _extract_best_from_checkpoint(last_ckpt)
        if best_from_last:
            candidate = (
                best_from_last
                if Path(best_from_last).is_absolute()
                else base_path / best_from_last
            )
            if candidate.exists():
                return candidate

    candidates = [p for p in base_path.glob("*.ckpt") if p.is_file() and p.name != "last.ckpt"]
    if candidates:
        # save_top_k=1 so the first non-last ckpt should be the best one
        candidates.sort()
        return candidates[0]
    if last_ckpt.exists():
        return last_ckpt
    raise FileNotFoundError(f"No checkpoint files under {base_path}")



def parse_args():
    parser = argparse.ArgumentParser(description="Train Equiformer-v2 MOF with PyTorch Lightning.")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="datasets/dataset_uma_mof_r6s38.per.vol.shrink.pkl",
        help="Path to the serialized MOF dataset (1 Bar base dataset).",
    )
    parser.add_argument(
        "--extra-dataset-dir",
        type=str,
        default="data/coremof",
        help="Directory containing extra pressure CSV datasets (filename format: *.pressure_in_pa.csv).",
    )
    parser.add_argument("--project-name", type=str, default="equiv2_x3mat_mof_pl")
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--precision", default=32)
    parser.add_argument("--strategy", default="ddp_find_unused_parameters_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--train-site-batch-size",
        type=int,
        default=TRAIN_SITE_BATCH_SIZE,
        help="Number of MOF sites to batch per forward pass during training.",
    )
    parser.add_argument(
        "--eval-site-batch-size",
        type=int,
        default=EVAL_SITE_BATCH_SIZE,
        help="Number of MOF sites to batch per forward pass during eval/test.",
    )
    parser.add_argument(
        "--test-gap",
        type=float,
        default=TEST_GAP_ANGSTROM,
        help="Sampling gap (Å) for regenerating CIF inputs during testing.",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=DEFAULT_WARMUP_EPOCHS,
        help="Number of initial epochs that regenerate training samples on-the-fly.",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=None,
        help="Number of random samples to use for ablation experiments. If None, use full dataset.",
    )
    parser.add_argument(
        "--norm-epochs",
        type=int,
        default=DEFAULT_NORM_EPOCHS,
        help="Number of epochs for preconditioning with MinMax normalized targets. Set to 0 to disable.",
    )
    parser.add_argument(
        "--load-checkpoint",
        type=str,
        default=None,
        help=(
            "Path to a checkpoint file or directory to resume from the previous best validation model. "
            "When a directory is provided, the best validation checkpoint saved by this script is used."
        ),
    )
    parser.add_argument(
        "--isothermal",
        action="store_true",
        default=True,
        help="Enable isothermal (multi-pressure) mode with global pressure features.",
    )
    return parser.parse_args()


def _load_extra_pressure_datasets(extra_dir_path: Path) -> dict:
    extra_targets = {}
    if not extra_dir_path.exists() or not extra_dir_path.is_dir():
        raise FileNotFoundError(f"Extra dataset directory {extra_dir_path} not found or is not a directory.")

    print(f"Scanning {extra_dir_path} for extra pressure datasets...")
    for csv_file in extra_dir_path.glob("*.csv"):
        try:
            # Expecting filename format: ...<pressure_in_pa>.csv
            # Example: targets_names_cifs.mof.clean.75.csv
            stem = csv_file.stem
            pressure_part = stem.split('.')[-1]
            dataset_pressure_pa = float(pressure_part)
        except ValueError:
            print(f"Skipping {csv_file.name}: cannot parse pressure from filename (expected *.Pa.csv)")
            continue
            
        dataset_pressure_bar = dataset_pressure_pa / 100000.0
        print(f"Loading extra data for pressure {dataset_pressure_bar:.6f} Bar from {csv_file.name}...")
        
        # Strict Load: If pd.read_csv fails, it raises (good)
        df = pd.read_csv(csv_file, index_col=0) 
        
        if 'names' not in df.columns or 'targets' not in df.columns:
             raise ValueError(f"Columns 'names' and 'targets' are required but missing in {csv_file}")
             
        lookup = pd.Series(df.targets.values, index=df.names).to_dict()
        extra_targets[dataset_pressure_bar] = lookup
        
    return extra_targets


def main():
    args = parse_args()
    seed = args.seed
    pl.seed_everything(42, workers=True)
    
    # 1. Load Base Dataset (1 Bar)
    print(f"Loading base dataset from {args.dataset_path}...")
    base_dataset = joblib.load(args.dataset_path)
    
    # Prepare structures if warmup
    if args.warmup_epochs > 0 and hasattr(base_dataset, 'prepare_structures'):
        base_dataset.prepare_structures()
        
    # 2. Load Extra Pressures (from CSVs)
    extra_dir = Path(args.extra_dataset_dir)
    extra_targets = _load_extra_pressure_datasets(extra_dir)

    # 3. Create Merged Dataset
    full_dataset = IsothermalMergedDataset(base_dataset, extra_targets)
    
    # 4. Split: Replicate train_x3mat_gas_adsorption.py's random_split to determine MOF assignment,
    #    then expand each MOF's assignment to all its pressure variants.
    #
    #    Step 1: Use the SAME random_split(seed=1234) as train_x3mat_gas_adsorption.py on the base_dataset
    #            to determine which MOF indices belong to test vs trainval.
    #    Step 2: Use random_split(seed=user_seed) to split trainval into train and val.
    #    Step 3: Collect MOF names for each split, then assign all pressure variants accordingly.
    
    total_base = len(base_dataset)
    test_len_base = int(total_base * TEST_RATIO)
    trainval_len_base = total_base - test_len_base
    
    # Step 1: test split with fixed seed=1234 (identical to train_x3mat_gas_adsorption.py)
    generator_test = torch.Generator().manual_seed(1234)
    trainval_base, test_base = random_split(
        range(total_base), [trainval_len_base, test_len_base], generator=generator_test
    )
    
    # Step 2: train/val split with user seed (identical to train_x3mat_gas_adsorption.py)
    trainval_len = len(trainval_base)
    train_len_base = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
    val_len_base = trainval_len - train_len_base
    generator_trainval = torch.Generator().manual_seed(seed)
    train_base, val_base = random_split(
        trainval_base, [train_len_base, val_len_base], generator=generator_trainval
    )
    
    # Step 3: Collect MOF names for each split
    def _get_names_from_indices(base_ds, indices):
        names = set()
        for idx in indices:
            sample = base_ds[idx]
            name = getattr(sample, "name", None)
            if isinstance(name, list):
                name = name[0]
            if name:
                names.add(name)
        return names
    
    test_names = _get_names_from_indices(base_dataset, test_base)
    val_names = _get_names_from_indices(base_dataset, val_base)
    # train_names is implicitly everything else
    
    # Step 4: Assign merged dataset samples to splits based on MOF name membership
    train_indices, val_indices, test_indices = [], [], []
    for i, (base_idx, pressure, target) in enumerate(full_dataset.samples):
        name = full_dataset.groups[i]
        if name in test_names:
            test_indices.append(i)
        elif name in val_names:
            val_indices.append(i)
        else:
            train_indices.append(i)
    
    train_subset = Subset(full_dataset, train_indices)
    val_subset = Subset(full_dataset, val_indices)
    test_subset = Subset(full_dataset, test_indices)
    
    print(f"Split sizes (samples): Train={len(train_subset)}, Val={len(val_subset)}, Test={len(test_subset)}")
    
    # 5. DataModule
    data_module = IsothermalDataModule(
        train_subset, val_subset, test_subset,
        num_workers=args.num_workers,
        seed=seed
    )
    data_module.setup()
    
    # 6. Model Config
    model_config, target_dim = _prepare_model_config(base_dataset, DEFAULT_MODEL_CONFIG)
    # Enable global features when isothermal mode is on
    if args.isothermal:
        model_config["isothermal"] = True
        model_config["num_global_features"] = 1
    
    print(args)
    print(model_config)

    # 7. Model setup
    element_list = getattr(full_dataset, "element_lists", [])
    dataset_radius = getattr(full_dataset, "radius", model_config.get("max_radius", 6.0))
    dataset_max_neighbors = model_config.get("max_neighbors", 512)
    gas_mol_mass = getattr(full_dataset, "gas_mol_mass", None)
    
    if gas_mol_mass is None:
        raise ValueError("Dataset must carry gas_mol_mass for per-gram evaluation.")

    gas_tensor = torch.as_tensor(gas_mol_mass, dtype=torch.float32)
    if gas_tensor.ndim == 0: gas_tensor = gas_tensor.view(1)
    if gas_tensor.numel() == 1 and target_dim > 1:
        gas_tensor = gas_tensor.expand(target_dim)
    
    
    ckpt_to_load = None
    if args.load_checkpoint:
        ckpt_base = Path(args.load_checkpoint)
        # Strict loading: allow _find_best_checkpoint_path to raise FileNotFoundError if missing
        ckpt_to_load = _find_best_checkpoint_path(ckpt_base)
        print(f"[checkpoint] Loading weights from {ckpt_to_load}...")
        
    run_name = _build_run_name()
    checkpoint_dir = Path("checkpoints") / args.project_name / run_name
    
    model = EquiformerEnergyModule(
        model_config=model_config,
        lr=args.lr,
        min_lr=args.min_lr,
        train_site_batch_size=args.train_site_batch_size,
        eval_site_batch_size=args.eval_site_batch_size,
        max_epochs=args.max_epochs,
        gas_mol_mass=gas_tensor,
        element_list=element_list,
        site_radius=dataset_radius,
        site_max_neighbors=dataset_max_neighbors,
        test_gap=args.test_gap,
        warmup_epochs=args.warmup_epochs,
        dataset=full_dataset, 
        norm_epochs=args.norm_epochs,
        target_min=data_module.target_min,
        target_max=data_module.target_max,
    )

    # Compute z-score normalization stats for log(global_attr) from the
    # training subset and copy them into the model buffers. This keeps the
    # MLP global encoder in a numerically healthy input range and is
    # essential for separating widely-spaced pressures (e.g. 1 Pa vs 1 Bar).
    if args.isothermal and hasattr(model.model, "log_global_mean"):
        # Read pressures directly from full_dataset.samples to avoid
        # cloning every Data object via __getitem__.
        pressures = []
        for merged_idx in train_subset.indices:
            _, pressure, _ = full_dataset.samples[merged_idx]
            pressures.append(float(pressure))
        if pressures:
            log_vals = torch.log(torch.tensor(pressures, dtype=torch.float32).clamp(min=1e-8)).view(-1, 1)
            mean = log_vals.mean(dim=0)
            std = log_vals.std(dim=0).clamp(min=1e-6)
            model.model.log_global_mean.copy_(mean)
            model.model.log_global_std.copy_(std)
            print(f"[global-feat] log(global_attr) stats from train: "
                  f"mean={mean.tolist()} std={std.tolist()} (n={log_vals.shape[0]})")
        else:
            print("[global-feat] WARNING: no global_attr found in train subset; "
                  "log_global_mean/std left at default (0, 1).")
    
    # Load weights with strict=False
    if ckpt_to_load:
        print(f"[checkpoint] Loading state dict (strict=False) from {ckpt_to_load}")
        checkpoint = torch.load(ckpt_to_load, map_location=model.device)
        state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
        keys = model.load_state_dict(state_dict, strict=False)
        print(f"[checkpoint] Missing keys: {len(keys.missing_keys)}")
        if len(keys.missing_keys) > 0:
            print(f"Sample missing: {keys.missing_keys[:5]}")
        print(f"[checkpoint] Unexpected keys: {len(keys.unexpected_keys)}")
        
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="epoch{epoch:03d}",
        save_top_k=1,
        save_last=True,
        monitor="val_mae",
        mode="min",
    )

    callbacks = [
        checkpoint_callback,
        LearningRateMonitor(logging_interval="epoch"),
        WandbCallback(args.project_name, model_config, checkpoint_dir),
    ]

    logger = CSVLogger(
        save_dir="wandblog",
        name=args.project_name,
        version=run_name,
    )

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        devices=args.devices,
        strategy=args.strategy,
        precision=args.precision,
        callbacks=callbacks,
        logger=logger,
        default_root_dir=str(checkpoint_dir),
        accumulate_grad_batches=1
    )

    trainer.fit(model, datamodule=data_module, ckpt_path=None)
    trainer.test(model, datamodule=data_module, ckpt_path="best")

    best_mae = checkpoint_callback.best_model_score
    if best_mae is not None:
        best_value = float(best_mae)
    else:
        best_value = float("nan")

    @rank_zero_only
    def _write_best(mae_value: float):
        with open("best_eqv2.txt", "w") as f:
            f.write(str(mae_value))

    _write_best(best_value)


if __name__ == "__main__":
    main()
