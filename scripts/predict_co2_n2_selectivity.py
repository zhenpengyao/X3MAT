#!/usr/bin/env python
"""
Inference script for X3MAT dual-gas mixture adsorption model (selectivity).
Loads a checkpoint from train_x3mat_gas_adsorption.py (num_targets=2), reads all CIF files
from a folder, computes site-level predictions and outputs:
1. Predicted adsorption quantities for two gases (CO2, N2)
2. CO2/N2 selectivity ratio (y[0]/y[1]), clamped to [1e-4, 1e6]

Usage:
    micromamba activate eqv2
    python predict_co2_n2_selectivity.py \
        --checkpoint-dir <checkpoint_dir> \
        --cif-dir <cif_folder> \
        --output-dir <output_folder> \
        --step-size 0.5 \
        --radius 6.0
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Structure
from torch_geometric.data import Batch, Data
from tqdm import tqdm

# Import from local modules
from utils import (
    find_neighbor_atoms,
    get_element_onehot,
    get_evenly_spaced_points,
    shrink_structure,
)

# Import model
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from net import EquiformerV2_OC20

# Selectivity clamping constants
ADS_FLOOR = 1e-4
SELECTIVITY_MAX = 1e6


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inference script for X3MAT dual-gas model (CO2/N2 selectivity)."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        required=True,
        help="Path to the checkpoint directory (containing config.json and .ckpt file).",
    )
    parser.add_argument(
        "--cif-dir",
        type=str,
        required=True,
        help="Path to folder containing CIF files to process.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./inference_output",
        help="Directory to save output files.",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=0.5,
        help="Step size (in Angstrom) for sampling sites in the structure.",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=6.0,
        help="Radius (in Angstrom) for finding neighbor atoms around each site.",
    )
    parser.add_argument(
        "--inference-batch",
        type=int,
        default=64,
        help="Batch size for inference.",
    )
    parser.add_argument(
        "--element-list",
        type=str,
        default=None,
        help="Path to element list file (one element per line). If not provided, uses default MOF elements.",
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="Disable CUDA even if available.",
    )
    return parser.parse_args()


# Default element list for MOF structures
DEFAULT_ELEMENT_LIST = [
    'H', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Na', 'Mg', 'Al', 'Si',
    'P', 'S', 'Cl', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co',
    'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Rb', 'Sr', 'Y',
    'Zr', 'Nb', 'Mo', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb',
    'Te', 'I', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd',
    'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf', 'W', 'Re', 'Ir',
    'Pt', 'Au', 'Hg', 'Pb', 'Bi', 'Fm', 'Md', 'No', 'Lr', 'Rf', 'Db',
]


def load_element_list(path: str | None) -> list[str]:
    """Load element list from file or return default."""
    if path is None:
        return DEFAULT_ELEMENT_LIST
    with open(path, "r") as f:
        elements = [line.strip() for line in f if line.strip()]
    return elements


def find_best_checkpoint(checkpoint_dir: Path) -> Path:
    """Find the best checkpoint file in the directory."""
    ckpt_files = list(checkpoint_dir.glob("*.ckpt"))
    ckpt_files = [f for f in ckpt_files if f.name != "last.ckpt"]

    if ckpt_files:
        ckpt_files.sort()
        return ckpt_files[0]

    last_ckpt = checkpoint_dir / "last.ckpt"
    if last_ckpt.exists():
        return last_ckpt

    raise FileNotFoundError(f"No checkpoint files found in {checkpoint_dir}")


def load_model(checkpoint_dir: Path, device: torch.device) -> tuple:
    """Load model from checkpoint directory."""
    config_path = checkpoint_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {checkpoint_dir}")

    with open(config_path, "r") as f:
        model_config = json.load(f)

    # Ensure num_targets=2 for dual-gas model
    num_targets = model_config.get("num_targets", 1)
    if num_targets != 2:
        print(
            f"Warning: Expected num_targets=2 for dual-gas model, got {num_targets}. "
            f"Proceeding anyway."
        )

    model = EquiformerV2_OC20(**model_config)

    ckpt_path = find_best_checkpoint(checkpoint_dir)
    print(f"Loading checkpoint from: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)

    # Remove 'model.' prefix if present (from Lightning module)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            new_state_dict[k[6:]] = v
        else:
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict, strict=False)
    model.to(device)
    model.eval()

    return model, model_config


def build_pyg_data_one_site(neighbours, atom_types, targets=0):
    """Build a single PyG Data object from neighbors and atom types."""
    assert len(neighbours) == len(atom_types)

    x = torch.tensor(atom_types, dtype=torch.float32)
    batch = torch.zeros(len(neighbours), dtype=torch.long)
    batch_lens = torch.tensor([len(x)])

    return Data(
        x=x,
        pos=torch.tensor(neighbours, dtype=torch.float32),
        y=torch.tensor([targets], dtype=torch.float32),
        batch=batch,
        structure_sites_length=1,
        natoms=batch_lens,
        atomic_numbers=torch.argmax(x, dim=1),
    )


def build_data_list_from_structure(
    structure: Structure,
    step_size: float,
    element_list: list[str],
    radius: float = 6.0,
    critical_neighbours_num: int = 2,
) -> tuple[list[Data], list[list[float]], int]:
    """
    Build PyG data list from a structure using evenly spaced points.
    Returns (data_list, center_list, total_site_length).
    """
    points = get_evenly_spaced_points(structure, step_size)
    total_points = len(points)
    print(f"Total sampling points: {total_points}")

    neighbors_coords, neighbors_elements = find_neighbor_atoms(
        structure, points, radius, verbose=True
    )

    # Filter out points with too few neighbors (vacuum sites)
    points = np.array(points)
    mask = [
        len(neighbors_elements[i]) > critical_neighbours_num
        for i in range(len(neighbors_elements))
    ]
    neighbors_coords = [
        neighbors_coords[i] for i in range(len(neighbors_coords)) if mask[i]
    ]
    neighbors_elements = [
        neighbors_elements[i] for i in range(len(neighbors_elements)) if mask[i]
    ]
    points = points[mask]
    center_list = points.tolist()

    print(f"Valid sites after filtering: {len(center_list)}")

    data_list = []
    for coords, elements in tqdm(
        zip(neighbors_coords, neighbors_elements),
        total=len(neighbors_coords),
        desc="Building PyG data",
    ):
        atom_types = [get_element_onehot(element, element_list) for element in elements]
        data = build_pyg_data_one_site(coords, atom_types)
        data_list.append(data)

    return data_list, center_list, total_points


def inference_dual_gas(
    model: torch.nn.Module,
    data_list: list[Data],
    device: torch.device,
    inference_batch: int = 64,
) -> np.ndarray:
    """
    Run inference on data list for a dual-gas model.
    Returns predictions of shape (num_sites, 2).
    """
    model.eval()

    all_preds: list[torch.Tensor] = []

    with torch.no_grad():
        for start in tqdm(
            range(0, len(data_list), inference_batch), desc="Inference"
        ):
            batch_data = data_list[start : start + inference_batch]
            batch = Batch.from_data_list(batch_data).to(device)
            preds = model(batch).detach().cpu()
            # preds shape: (batch_size, 2) for dual-gas model
            if preds.ndim == 1:
                preds = preds.unsqueeze(-1)
            all_preds.append(preds)

    # (total_sites, 2)
    return torch.cat(all_preds, dim=0).numpy()


def compute_selectivity(ads_co2: float, ads_n2: float) -> float:
    """
    Compute CO2/N2 selectivity with clamping.
    If either adsorption value < ADS_FLOOR, clamp it to ADS_FLOOR.
    Selectivity is capped at SELECTIVITY_MAX.
    """
    ads_co2 = max(ads_co2, ADS_FLOOR)
    ads_n2 = max(ads_n2, ADS_FLOOR)
    selectivity = ads_co2 / ads_n2
    selectivity = min(selectivity, SELECTIVITY_MAX)
    return selectivity


def process_single_cif(
    cif_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    element_list: list[str],
    step_size: float,
    radius: float,
    inference_batch: int,
    output_dir: Path,
) -> dict:
    """Process a single CIF file for dual-gas selectivity prediction."""
    name = cif_path.stem
    print(f"\n{'='*60}")
    print(f"Processing: {name}")
    print(f"{'='*60}")

    # Load and shrink structure
    structure = Structure.from_file(str(cif_path))
    structure = shrink_structure(structure)

    # Build data list
    data_list, center_list, total_sites = build_data_list_from_structure(
        structure, step_size, element_list, radius
    )

    if len(data_list) == 0:
        print(f"Warning: No valid sites found for {name}. Skipping.")
        return {"name": name, "error": "No valid sites"}

    # Run inference — returns (num_sites, 2)
    pred_dual = inference_dual_gas(model, data_list, device, inference_batch)

    # pred_dual[:, 0] = CO2 contributions, pred_dual[:, 1] = N2 contributions
    pred_sum_co2 = float(pred_dual[:, 0].sum())
    pred_sum_n2 = float(pred_dual[:, 1].sum())

    pred_avg_co2 = pred_sum_co2 / len(data_list)
    pred_avg_n2 = pred_sum_n2 / len(data_list)

    pred_avg_total_co2 = pred_sum_co2 / total_sites
    pred_avg_total_n2 = pred_sum_n2 / total_sites

    # Compute selectivity using averaged predictions (over all sites)
    selectivity = compute_selectivity(pred_avg_total_co2, pred_avg_total_n2)

    print(f"Prediction Summary for {name}:")
    print(f"  CO2 — Sum: {pred_sum_co2:.4f}, Avg(valid): {pred_avg_co2:.4f}, Avg(all): {pred_avg_total_co2:.4f}")
    print(f"  N2  — Sum: {pred_sum_n2:.4f}, Avg(valid): {pred_avg_n2:.4f}, Avg(all): {pred_avg_total_n2:.4f}")
    print(f"  CO2/N2 Selectivity: {selectivity:.4f}")
    print(f"  Total sites: {total_sites}, Valid sites: {len(data_list)}")

    # Create output directory for this structure
    struct_output_dir = output_dir / name
    struct_output_dir.mkdir(parents=True, exist_ok=True)

    # Save predictions to file
    pred_file = struct_output_dir / "predictions.txt"
    with open(pred_file, "w") as f:
        f.write(f"Structure: {name}\n")
        f.write(f"CIF file: {cif_path}\n")
        f.write(f"Step size: {step_size} Å\n")
        f.write(f"Radius: {radius} Å\n")
        f.write(f"Total sites: {total_sites}\n")
        f.write(f"Valid sites: {len(data_list)}\n")
        f.write(f"\n--- CO2 (y[0]) ---\n")
        f.write(f"Sum of contributions: {pred_sum_co2:.6f}\n")
        f.write(f"Average (valid sites): {pred_avg_co2:.6f}\n")
        f.write(f"Average (all sites): {pred_avg_total_co2:.6f}\n")
        f.write(f"\n--- N2 (y[1]) ---\n")
        f.write(f"Sum of contributions: {pred_sum_n2:.6f}\n")
        f.write(f"Average (valid sites): {pred_avg_n2:.6f}\n")
        f.write(f"Average (all sites): {pred_avg_total_n2:.6f}\n")
        f.write(f"\n--- Selectivity ---\n")
        f.write(f"CO2/N2 Selectivity: {selectivity:.6f}\n")
        f.write(f"(adsorption values clamped to >= {ADS_FLOOR}, selectivity capped at {SELECTIVITY_MAX})\n")

    # Save site-level predictions (both gases)
    site_pred_file = struct_output_dir / "site_predictions.csv"
    with open(site_pred_file, "w") as f:
        f.write("x,y,z,contribution_co2,contribution_n2\n")
        for center, pred in zip(center_list, pred_dual):
            f.write(
                f"{center[0]:.6f},{center[1]:.6f},{center[2]:.6f},"
                f"{pred[0]:.6f},{pred[1]:.6f}\n"
            )

    return {
        "name": name,
        "total_sites": total_sites,
        "valid_sites": len(data_list),
        "pred_sum_co2": pred_sum_co2,
        "pred_sum_n2": pred_sum_n2,
        "pred_avg_valid_co2": pred_avg_co2,
        "pred_avg_valid_n2": pred_avg_n2,
        "pred_avg_total_co2": pred_avg_total_co2,
        "pred_avg_total_n2": pred_avg_total_n2,
        "selectivity": selectivity,
    }


def main():
    args = parse_args()

    # Setup device
    if args.no_cuda or not torch.cuda.is_available():
        device = torch.device("cpu")
        print("Using CPU for inference.")
    else:
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")

    # Load element list
    element_list = load_element_list(args.element_list)
    print(f"Element list size: {len(element_list)}")

    # Load model
    checkpoint_dir = Path(args.checkpoint_dir)
    model, model_config = load_model(checkpoint_dir, device)
    print(f"Model loaded successfully.")
    print(f"Model config: {json.dumps(model_config, indent=2)}")

    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all CIF files
    cif_dir = Path(args.cif_dir)
    cif_files = list(cif_dir.glob("*.cif")) + list(cif_dir.glob("*.CIF"))

    if not cif_files:
        print(f"No CIF files found in {cif_dir}")
        return

    print(f"\nFound {len(cif_files)} CIF files to process.")

    # Process each CIF file
    results = []
    for cif_path in cif_files:
        try:
            result = process_single_cif(
                cif_path=cif_path,
                model=model,
                device=device,
                element_list=element_list,
                step_size=args.step_size,
                radius=args.radius,
                inference_batch=args.inference_batch,
                output_dir=output_dir,
            )
            results.append(result)
        except Exception as e:
            print(f"Error processing {cif_path}: {e}")
            results.append({"name": cif_path.stem, "error": str(e)})

    # Save summary results
    summary_file = output_dir / "summary.csv"
    with open(summary_file, "w") as f:
        f.write(
            "name,total_sites,valid_sites,"
            "pred_sum_co2,pred_sum_n2,"
            "pred_avg_valid_co2,pred_avg_valid_n2,"
            "pred_avg_total_co2,pred_avg_total_n2,"
            "selectivity,error\n"
        )
        for r in results:
            if "error" in r:
                f.write(f"{r['name']},,,,,,,,,,{r.get('error', '')}\n")
            else:
                f.write(
                    f"{r['name']},{r['total_sites']},{r['valid_sites']},"
                    f"{r['pred_sum_co2']:.6f},{r['pred_sum_n2']:.6f},"
                    f"{r['pred_avg_valid_co2']:.6f},{r['pred_avg_valid_n2']:.6f},"
                    f"{r['pred_avg_total_co2']:.6f},{r['pred_avg_total_n2']:.6f},"
                    f"{r['selectivity']:.6f},\n"
                )

    print(f"\n{'='*60}")
    print(f"Processing complete!")
    print(f"Results saved to: {output_dir}")
    print(f"Summary file: {summary_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
