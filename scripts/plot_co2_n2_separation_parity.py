# ====
# Parity plot for the multi-gas (CO2 / N2) MOF model (PL backend, see scripts/train_x3mat_gas_adsorption.py).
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
        description="Parity plot for multi-gas (CO2/N2) MOF model (PL backend)."
    )
    p.add_argument(
        "--dataset-path",
        default="data/coremof/dataset_mix_onehot_r6s4.per_vol.shrink.pkl",
    )
    p.add_argument(
        "--ckpt",
        required=True,
        help="Path to a .ckpt file or a checkpoint directory (containing config.json).",
    )
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--eval-site-batch-size", type=int, default=16)
    p.add_argument("--test-gap", type=float, default=TEST_GAP_ANGSTROM)
    p.add_argument("--co2-limit", type=float, default=600.0)
    p.add_argument("--n2-limit", type=float, default=None,
                   help="If omitted, uses max(y_pred[:, 1]).")
    p.add_argument("--out-co2", default="figures/mix_y_true_vs_y_pred_CO2.svg")
    p.add_argument("--out-n2", default="figures/mix_y_true_vs_y_pred_N2.svg")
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
    return module, model_cfg, target_dim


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


def _hexbin_plot(y_true, y_pred, limit, out_path):
    extent = [0, limit, 0, limit]
    mask = (y_pred <= limit) & (y_true <= limit)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.hexbin(y_true[mask], y_pred[mask], gridsize=30, cmap="Blues",
               alpha=0.8, bins="log", extent=extent)
    
    ax = plt.gca()
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    
    ax.tick_params(width=1.8, length=6)
    
    plt.xlim(0, limit)
    plt.ylim(0, limit)
    plt.plot([0, limit], [0, limit], color="black", linestyle="-", linewidth=1.5)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"[out] wrote parity plot -> {out_path}")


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
    module, _, target_dim = _build_module(
        ckpt_dir, dataset, args.eval_site_batch_size, args.test_gap
    )
    if target_dim != 2:
        print(f"[warn] expected 2 targets (CO2, N2) but dataset has {target_dim}.")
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
            y_pred.append(pred.detach().cpu().view(-1).numpy())
            y_true.append(target.detach().cpu().view(-1).numpy())

    y_true = np.stack(y_true)
    y_pred = np.stack(y_pred)
    print("y_true.shape", y_true.shape)
    print("y_pred.shape", y_pred.shape)

    y_true_ = y_true
    y_pred_ = np.where(y_pred < 0, 0, y_pred)

    MAE_CO2 = mean_absolute_error(y_true_[:, 0], y_pred_[:, 0])
    R2_CO2 = r2_score(y_true_[:, 0], y_pred_[:, 0])
    RMSE_CO2 = root_mean_squared_error(y_true_[:, 0], y_pred_[:, 0])
    MAPE_CO2 = mean_absolute_percentage_error(y_true_[:, 0], y_pred_[:, 0])

    MAE_N2 = mean_absolute_error(y_true_[:, 1], y_pred_[:, 1])
    R2_N2 = r2_score(y_true_[:, 1], y_pred_[:, 1])
    RMSE_N2 = root_mean_squared_error(y_true_[:, 1], y_pred_[:, 1])
    MAPE_N2 = mean_absolute_percentage_error(y_true_[:, 1], y_pred_[:, 1])

    MAE_overall = mean_absolute_error(y_true_.flatten(), y_pred_.flatten())
    R2_overall = r2_score(y_true_.flatten(), y_pred_.flatten())
    RMSE_overall = root_mean_squared_error(y_true_.flatten(), y_pred_.flatten())
    MAPE_overall = mean_absolute_percentage_error(y_true_.flatten(), y_pred_.flatten())

    print("Mix test set results:")
    print(f"CO2 - MAE: {MAE_CO2}, R2: {R2_CO2}, RMSE: {RMSE_CO2}, MAPE: {MAPE_CO2}")
    print(f"N2  - MAE: {MAE_N2}, R2: {R2_N2}, RMSE: {RMSE_N2}, MAPE: {MAPE_N2}")
    print(f"Overall - MAE: {MAE_overall}, R2: {R2_overall}, RMSE: {RMSE_overall}, MAPE: {MAPE_overall}")

    n2_limit = args.n2_limit if args.n2_limit is not None else float(np.max(y_pred_[:, 1]))

    _hexbin_plot(y_true_[:, 0], y_pred_[:, 0], args.co2_limit, args.out_co2)
    _hexbin_plot(y_true_[:, 1], y_pred_[:, 1], n2_limit, args.out_n2)


if __name__ == "__main__":
    main()
