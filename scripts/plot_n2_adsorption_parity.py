# ====
# Parity plot for the single-gas MOF model (PL backend, see scripts/train_x3mat_gas_adsorption.py).
# Uses MOFDataModule so the test split is BYTE-IDENTICAL to training (seed=1234).
# ====

import argparse
import json
import os
from pathlib import Path

# ============ SETTINGS FOR REPRODUCIBILITY ============
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "42"

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from tqdm import tqdm

torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from train_x3mat_gas_adsorption import (  # noqa: E402
    DEFAULT_MODEL_CONFIG,
    TEST_GAP_ANGSTROM,
    EquiformerEnergyModule,
    MOFDataModule,
    _find_best_checkpoint_path,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Parity plot for single-gas MOF model (PL backend)."
    )
    p.add_argument(
        "--dataset-path",
        default="data/coremof/dataset_mof_onehot_r6s4.per_vol.shrink.pkl",
    )
    p.add_argument(
        "--ckpt",
        required=True,
        help="Path to a .ckpt file or a checkpoint directory (containing config.json).",
    )
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--eval-site-batch-size", type=int, default=16)
    p.add_argument("--test-gap", type=float, default=TEST_GAP_ANGSTROM)
    p.add_argument("--unit-scale", type=float, default=1.249,
                   help="Multiplicative scale applied to predictions and targets "
                        "(matches the legacy script: per-vol -> cm3/cm3 STP).")
    p.add_argument("--n2-limit", type=float, default=720.0,
                   help="Plot extent (after unit-scaling).")
    p.add_argument("--out", default="figures/mof_y_true_vs_y_pred.svg")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, default=None,
                   help="Optionally cap the number of evaluated test samples (debug).")
    return p.parse_args()


def _resolve_ckpt(ckpt_arg: str):
    base = Path(ckpt_arg)
    if base.is_file():
        return base, base.parent
    ckpt_file = _find_best_checkpoint_path(base)
    return ckpt_file, base


def _build_module(ckpt_dir: Path, dataset, eval_bs: int, test_gap: float):
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found alongside checkpoint: {cfg_path}")
    base_cfg = json.loads(cfg_path.read_text())
    model_cfg = dict(DEFAULT_MODEL_CONFIG)
    model_cfg.update(base_cfg)

    target_dim = int(dataset[0].y.numel()) if hasattr(dataset[0], "y") else 1
    model_cfg["num_targets"] = target_dim

    element_list = getattr(dataset, "element_lists", [])
    radius = getattr(dataset, "radius", model_cfg.get("max_radius", 6.0))
    gas_mol_mass = getattr(dataset, "gas_mol_mass", None)
    if gas_mol_mass is None:
        raise ValueError("Dataset must carry gas_mol_mass for the PL EquiformerEnergyModule.")
    gas_tensor = torch.as_tensor(gas_mol_mass, dtype=torch.float32).view(-1)
    if gas_tensor.numel() == 1 and target_dim > 1:
        gas_tensor = gas_tensor.expand(target_dim)

    module = EquiformerEnergyModule(
        model_config=model_cfg,
        lr=1e-3,
        min_lr=1e-4,
        train_site_batch_size=eval_bs,
        eval_site_batch_size=eval_bs,
        max_epochs=1,
        gas_mol_mass=gas_tensor,
        element_list=element_list,
        site_radius=radius,
        site_max_neighbors=model_cfg.get("max_neighbors", 512),
        test_gap=test_gap,
        rewrite_epochs=0,
        dataset=dataset,
    )
    return module, model_cfg


def _load_state(module: EquiformerEnergyModule, ckpt_file: Path):
    print(f"[ckpt] loading {ckpt_file}")
    state = torch.load(ckpt_file, map_location="cpu")
    sd = state.get("state_dict", state)
    info = module.load_state_dict(sd, strict=False)
    print(f"[ckpt] missing={len(info.missing_keys)} unexpected={len(info.unexpected_keys)}")
    if info.missing_keys:
        print("       sample missing:", info.missing_keys[:5])
    if info.unexpected_keys:
        print("       sample unexpected:", info.unexpected_keys[:5])


def main():
    args = parse_args()

    print(f"[data] loading {args.dataset_path}")
    dataset = joblib.load(args.dataset_path)
    print("Number of elements:", len(getattr(dataset, "element_lists", [])))
    print("Dataset size:", len(dataset))

    # IDENTICAL split to training: seed=1234 fixes the test split inside MOFDataModule.
    data_module = MOFDataModule(dataset, num_workers=0, seed=args.seed)
    data_module.setup()
    test_subset = data_module.test_data
    print(f"[split] test size = {len(test_subset)}")

    ckpt_file, ckpt_dir = _resolve_ckpt(args.ckpt)
    module, _ = _build_module(ckpt_dir, dataset, args.eval_site_batch_size, args.test_gap)
    _load_state(module, ckpt_file)

    module.to(args.device)
    module.eval()

    indices = list(range(len(test_subset)))
    if args.limit is not None:
        indices = indices[: args.limit]

    y_pred, y_true = [], []
    with torch.no_grad():
        for i in tqdm(indices, desc="test"):
            sample = test_subset[i]
            try:
                pred, target, _ = module._predict_single(
                    sample,
                    args.eval_site_batch_size,
                    regenerate_from_cif=True,
                    is_test=True,
                    gap=args.test_gap,
                )
            except Exception as e:  # noqa: BLE001
                name = getattr(sample, "name", None)
                print(f"[warn] skip idx={i} name={name}: {e}")
                continue
            y_pred.append(float(pred.detach().cpu().view(-1)[0].item()))
            y_true.append(float(target.detach().cpu().view(-1)[0].item()))
            print(f"{len(y_pred)}/{len(indices)}: pred={y_pred[-1]:.4f}, true={y_true[-1]:.4f}")

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    print("y_true.shape", y_true.shape)
    print("y_pred.shape", y_pred.shape)

    y_true_ = y_true * args.unit_scale
    y_pred_ = y_pred * args.unit_scale
    y_pred_ = np.where(y_pred_ < 0, 0, y_pred_)

    MAE = mean_absolute_error(y_true_, y_pred_)
    R2 = r2_score(y_true_, y_pred_)
    RMSE = root_mean_squared_error(y_true_, y_pred_)
    MAPE = mean_absolute_percentage_error(y_true_, y_pred_)

    print("MOF test set results:")
    print(f"MAE: {MAE}, R2: {R2}, RMSE: {RMSE}, MAPE: {MAPE}")

    n2_limit = args.n2_limit
    mask = (y_pred_ <= n2_limit) & (y_true_ <= n2_limit)
    extent = [0, n2_limit, 0, n2_limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 6))
    plt.hexbin(y_true_[mask], y_pred_[mask], gridsize=30, cmap="Blues",
               alpha=0.8, bins="log", extent=extent)

    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    
    ax.tick_params(width=1.8, length=6)

    plt.xlim(0, n2_limit)
    plt.ylim(0, n2_limit)
    plt.plot([0, n2_limit], [0, n2_limit], color="black", linestyle="-", linewidth=1.5)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"[out] wrote parity plot -> {out_path}")


if __name__ == "__main__":
    main()
