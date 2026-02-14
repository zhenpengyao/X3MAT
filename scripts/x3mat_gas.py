
import argparse
import json
import os

# ============ 确定性设置 (必须在导入torch之前) ============
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "42"

from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pytorch_lightning as pl
import torch

# 启用PyTorch全局确定性模式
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
inp_features_len = 2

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
    "envelope_cutoff": 12,
    "alpha_drop": 0.0,
    "drop_path_rate": 0.0,
    "proj_drop": 0.0,
    "weight_init": "uniform",
    "avg_degree": 5, 
    "energy_scale": 1
}


# DEFAULT_MODEL_CONFIG = {
#     "num_atoms": inp_features_len,
#     "bond_feat_dim": 1,
#     "num_targets": 1,
#     "use_pbc": False,
#     "regress_forces": False,
#     "otf_graph": True,
#     "max_neighbors": 80, # 20
#     "max_radius": 32.0, # 12
#     "max_num_elements": inp_features_len,
#     "num_layers": 2, # 12
#     "sphere_channels": 24, # 128
#     "attn_hidden_channels": 16,  # 64 [64, 96] This determines the hidden size of message passing. Do not necessarily use 96.
#     "num_heads": 4, # 16
#     "attn_alpha_channels": 16,  # 64 Not used when `use_s2_act_attn` is True.
#     "attn_value_channels": 8, # 16
#     "ffn_hidden_channels": 32, # 128
#     "norm_type": "layer_norm_sh",  # ['rms_norm_sh', 'layer_norm', 'layer_norm_sh']
#     "lmax_list": [3], # [6]
#     "mmax_list": [2],
#     # "grid_resolution": 14,  # 18 [18, 16, 14, None] For `None`, simply comment this line.
#     "num_sphere_samples": 256, # 128
#     "edge_channels": 24, # 128
#     "use_atom_edge_embedding": True,
#     "share_atom_edge_embedding": False,  # If `True`, `use_atom_edge_embedding` must be `True` and the atom edge embedding will be shared across all blocks.
#     "distance_function": "gaussian",
#     "num_distance_basis": 512,  # not used
#     "attn_activation": "silu",
#     "use_s2_act_attn": False,  # [False, True] Switch between attention after S2 activation or the original EquiformerV1 attention.
#     "use_attn_renorm": True,  # Attention re-normalization. Used for ablation study.
#     "ffn_activation": "silu",  # ['silu', 'swiglu']
#     "use_gate_act": False,  # [True, False] Switch between gate activation and S2 activation
#     "use_grid_mlp": False,  # True [False, True] If `True`, use projecting to grids and performing MLPs for FFNs.
#     "use_sep_s2_act": True,  # Separable S2 activation. Used for ablation study.
#     "alpha_drop": 0.2,  # [0.0, 0.1]
#     "drop_path_rate": 0.05,  # [0.0, 0.05]
#     "proj_drop": 0.0,
#     "weight_init": "uniform",  # ['uniform', 'normal']
#     # "use_uma_grid_mlp": True,     # 使用UMA风格的GridAtomwise FFN
# }

# root_dir = "checkpoints/x3mat_mof/20251214-195150/"

# DEFAULT_MODEL_CONFIG = json.loads(open(os.path.join(root_dir, "config.json")).read())

# # DEFAULT_MODEL_CONFIG["env_cutoff"] = 12 # window size
# DEFAULT_MODEL_CONFIG["max_neighbors"] = 2048 # larger neighbor lists for complicated COREMOF datasets
# DEFAULT_MODEL_CONFIG["max_num_elements"] = inp_features_len 
# DEFAULT_MODEL_CONFIG["num_atoms"] = inp_features_len 
# DEFAULT_MODEL_CONFIG["use_uma_grid_mlp"] = True 
# DEFAULT_MODEL_CONFIG["use_gate_act"] = True 
# DEFAULT_MODEL_CONFIG["use_sep_s2_act"] = False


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

        preds: list[torch.Tensor] = []
        for start in range(0, len(site_graphs), chunk_size):
            batch_sites = Batch.from_data_list(site_graphs[start : start + chunk_size]).to(
                self.device
            )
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

        if self.trainer is None or self.trainer.global_rank == 0:
            self.test_preds.append(gathered_pred.reshape(-1).cpu())
            self.test_targets.append(gathered_target.reshape(-1).cpu())
            if gathered_density is not None:
                self.test_densities.append(gathered_density.reshape(-1).cpu())

    def on_test_epoch_end(self):
        if not self.test_preds or not self.test_targets:
            return

        preds = torch.cat(self.test_preds).float()
        targets = torch.cat(self.test_targets).float()
        self.test_preds.clear()
        self.test_targets.clear()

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


class MOFDataModule(pl.LightningDataModule):
    def __init__(
        self,
        dataset: Dataset,
        num_workers: int,
        seed: int = 42,
        subset_size: Optional[int] = None,
    ):
        super().__init__()
        self.dataset = dataset
        self.num_workers = num_workers
        self.seed = seed
        self.subset_size = subset_size
        self.train_data = None
        self.val_data = None
        self.test_data = None
        # Target normalization statistics (computed from training set)
        self.target_min: Optional[torch.Tensor] = None
        self.target_max: Optional[torch.Tensor] = None

    def setup(self, stage: Optional[str] = None):
        if self.train_data is not None:
            return

        total_size = len(self.dataset)
        test_len = int(total_size * TEST_RATIO)
        trainval_len = total_size - test_len
        if trainval_len == 0 or test_len == 0:
            raise ValueError("Dataset too small for the requested split.")

        # Step 1: Split test set with fixed seed=1234 (test set is always the same)
        # Test set is split FIRST and is never touched by subset or seed changes
        generator_test = torch.Generator().manual_seed(1234)
        trainval_data, self.test_data = random_split(
            self.dataset,
            [trainval_len, test_len],
            generator=generator_test,
        )

        # Step 2: Apply subset to train+val portion only (test set remains untouched)
        if self.subset_size is not None:
            if self.subset_size > trainval_len:
                raise ValueError(
                    f"subset_size ({self.subset_size}) exceeds available train+val samples "
                    f"({trainval_len}). Must be <= {trainval_len} (85% of dataset)."
                )
            # Random subset from train+val with fixed seed=1234 for consistency
            generator_subset = torch.Generator().manual_seed(1234)
            indices = torch.randperm(trainval_len, generator=generator_subset)[:self.subset_size].tolist()
            trainval_data = Subset(trainval_data, indices)
            trainval_len = self.subset_size

        # Step 3: Split train/val with user-provided seed (can vary for different runs)
        train_len = int(trainval_len * TRAIN_RATIO / (TRAIN_RATIO + VAL_RATIO))
        val_len = trainval_len - train_len
        if train_len == 0 or val_len == 0:
            raise ValueError("Dataset too small for the requested train/val split.")

        generator_trainval = torch.Generator().manual_seed(self.seed)
        self.train_data, self.val_data = random_split(
            trainval_data,
            [train_len, val_len],
            generator=generator_trainval,
        )

        # Compute target statistics from training set for MinMax normalization
        self._compute_target_stats()

    def _compute_target_stats(self):
        """Compute min/max of targets from training set for normalization."""
        if self.train_data is None:
            return

        all_targets = []
        for sample in self.train_data:
            if hasattr(sample, "y"):
                all_targets.append(sample.y.view(-1))

        if not all_targets:
            return

        targets = torch.cat(all_targets, dim=0)
        # Per-dimension min/max for multi-target support
        target_dim = all_targets[0].numel()
        if target_dim > 1:
            # Stack and compute per-dimension
            stacked = torch.stack([t for t in all_targets], dim=0)  # (N, D)
            self.target_min = stacked.min(dim=0).values
            self.target_max = stacked.max(dim=0).values
        else:
            self.target_min = targets.min().view(1)
            self.target_max = targets.max().view(1)

        print(f"[MOFDataModule] Target stats from training set:")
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
        help="Path to the serialized MOF dataset.",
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
    return parser.parse_args()


def main():
    args = parse_args()
    seed = args.seed
    pl.seed_everything(42, workers=True)
    dataset = joblib.load(args.dataset_path)
    
    # Prepare structures from CIF if warmup is enabled (for faster random site generation)
    if args.warmup_epochs > 0 and hasattr(dataset, 'prepare_structures'):
        dataset.prepare_structures()
    
    model_config, target_dim = _prepare_model_config(dataset, DEFAULT_MODEL_CONFIG)

    print(args)
    print(model_config)
    print(target_dim)

    element_list = getattr(dataset, "element_lists", [])
    dataset_radius = getattr(dataset, "radius", model_config.get("max_radius", 6.0))
    dataset_max_neighbors = model_config.get("max_neighbors", 512)
    gas_mol_mass = getattr(dataset, "gas_mol_mass", None)
    if gas_mol_mass is None:
        raise ValueError("Dataset must carry gas_mol_mass for per-gram evaluation.")
    gas_tensor = torch.as_tensor(gas_mol_mass, dtype=torch.float32)
    if gas_tensor.ndim == 0:
        gas_tensor = gas_tensor.view(1)
    if gas_tensor.numel() == 1 and target_dim > 1:
        gas_tensor = gas_tensor.expand(target_dim)
    if gas_tensor.numel() not in (1, target_dim):
        raise ValueError("gas_mol_mass length must match target dimension or be scalar.")
        
    ckpt_to_load: Optional[Path] = None
    if args.load_checkpoint:
        ckpt_base = Path(args.load_checkpoint)
        ckpt_to_load = _find_best_checkpoint_path(ckpt_base)
        checkpoint_dir = ckpt_to_load.parent if ckpt_base.is_file() else ckpt_base
        run_name = checkpoint_dir.name
        os.environ["X3MAT_WANDB_RUN_NAME"] = run_name
        print(f"[checkpoint] Resuming from {ckpt_to_load}")
    else:
        run_name = _build_run_name()
        checkpoint_dir = Path("checkpoints") / args.project_name / run_name

    data_module = MOFDataModule(
        dataset,
        num_workers=args.num_workers,
        subset_size=args.subset_size,
        seed=seed,
    )
    # Setup data module to compute target statistics
    data_module.setup()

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
        dataset=dataset,
        norm_epochs=args.norm_epochs,
        target_min=data_module.target_min,
        target_max=data_module.target_max,
    )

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

    trainer.fit(model, datamodule=data_module, ckpt_path=str(ckpt_to_load) if ckpt_to_load else None)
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
