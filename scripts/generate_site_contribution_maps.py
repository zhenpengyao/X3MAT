import argparse
import json
import os
import sys
from glob import glob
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
    plot_contribution_plotly,
    shrink_structure,
)

# Import model
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from net import EquiformerV2_OC20


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inference script for X3MAT model with contribution map output."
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
        help="Directory to save output files and contribution maps.",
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
        "--projection",
        type=str,
        default="yz",
        choices=["xy", "xz", "yz"],
        help="Projection plane for contribution map.",
    )
    parser.add_argument(
        "--gridsize",
        type=int,
        nargs=2,
        default=[30, 30],
        help="Grid size for contribution map (default: 30 30).",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.0,
        help="Gaussian smoothing sigma for contribution map.",
    )
    parser.add_argument(
        "--section",
        type=float,
        default=None,
        help="Section position in fractional coordinates (0~1). If set, only sites near this section are used for contribution map.",
    )
    parser.add_argument(
        "--thickness",
        type=float,
        default=0.10,
        help="Thickness for section selection (default: 0.10).",
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="Disable CUDA even if available.",
    )
    return parser.parse_args()


# Default element list for MOF structures
DEFAULT_ELEMENT_LIST = ['H', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te', 'I', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf', 'W', 'Re', 'Ir', 'Pt', 'Au', 'Hg', 'Pb', 'Bi', 'Fm', 'Md', 'No', 'Lr', 'Rf', 'Db']


def load_element_list(path: str | None) -> list[str]:
    """Load element list from file or return default."""
    if path is None:
        return DEFAULT_ELEMENT_LIST
    with open(path, "r") as f:
        elements = [line.strip() for line in f if line.strip()]
    return elements


def find_best_checkpoint(checkpoint_dir: Path) -> Path:
    """Find the best checkpoint file in the directory."""
    # Look for best checkpoint (not last.ckpt)
    ckpt_files = list(checkpoint_dir.glob("*.ckpt"))
    ckpt_files = [f for f in ckpt_files if f.name != "last.ckpt"]
    
    if ckpt_files:
        # Sort and return the first (should be best by naming convention)
        ckpt_files.sort()
        return ckpt_files[0]
    
    # Fallback to last.ckpt
    last_ckpt = checkpoint_dir / "last.ckpt"
    if last_ckpt.exists():
        return last_ckpt
    
    raise FileNotFoundError(f"No checkpoint files found in {checkpoint_dir}")


def load_model(checkpoint_dir: Path, device: torch.device) -> tuple:
    """Load model from checkpoint directory."""
    # Load config
    config_path = checkpoint_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {checkpoint_dir}")
    
    with open(config_path, "r") as f:
        model_config = json.load(f)
    
    # Create model
    model = EquiformerV2_OC20(**model_config)
    
    # Find and load checkpoint
    ckpt_path = find_best_checkpoint(checkpoint_dir)
    print(f"Loading checkpoint from: {ckpt_path}")
    
    # Load state dict from Lightning checkpoint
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
    # Get evenly spaced sampling points
    points = get_evenly_spaced_points(structure, step_size)
    total_points = len(points)
    print(f"Total sampling points: {total_points}")
    
    # Find neighbors for each point
    neighbors_coords, neighbors_elements = find_neighbor_atoms(
        structure, points, radius, verbose=True
    )
    
    # Filter out points with too few neighbors (vacuum sites)
    points = np.array(points)
    mask = [len(neighbors_elements[i]) > critical_neighbours_num for i in range(len(neighbors_elements))]
    neighbors_coords = [neighbors_coords[i] for i in range(len(neighbors_coords)) if mask[i]]
    neighbors_elements = [neighbors_elements[i] for i in range(len(neighbors_elements)) if mask[i]]
    points = points[mask]
    center_list = points.tolist()
    
    print(f"Valid sites after filtering: {len(center_list)}")
    
    # Build PyG data for each site
    data_list = []
    for coords, elements in tqdm(zip(neighbors_coords, neighbors_elements), 
                                  total=len(neighbors_coords),
                                  desc="Building PyG data"):
        atom_types = [get_element_onehot(element, element_list) for element in elements]
        data = build_pyg_data_one_site(coords, atom_types)
        data_list.append(data)
    
    return data_list, center_list, total_points


def inference_contribution(
    model: torch.nn.Module,
    data_list: list[Data],
    device: torch.device,
    inference_batch: int = 64,
) -> np.ndarray:
    """Run inference on data list and return predictions."""
    model.eval()
    
    y_ml_tensor = torch.zeros(len(data_list))
    
    with torch.no_grad():
        for start in tqdm(range(0, len(data_list), inference_batch), desc="Inference"):
            batch_data = data_list[start:start + inference_batch]
            batch = Batch.from_data_list(batch_data).to(device)
            preds = model(batch).detach().cpu()
            y_ml_tensor[start:start + len(preds)] = preds.view(-1)
    
    return y_ml_tensor.numpy()


def process_single_cif(
    cif_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    element_list: list[str],
    step_size: float,
    radius: float,
    inference_batch: int,
    output_dir: Path,
    projection: str,
    gridsize: tuple[int, int],
    sigma: float,
    section: float | None = None,
    thickness: float = 0.10,
) -> dict:
    """Process a single CIF file and generate contribution map."""
    name = cif_path.stem
    print(f"\n{'='*60}")
    print(f"Processing: {name}")
    print(f"{'='*60}")
    
    # Load and shrink structure
    structure = Structure.from_file(str(cif_path))
    structure = shrink_structure(structure)
    
    lattice_par = structure.lattice.parameters
    
    # Build data list
    data_list, center_list, total_sites = build_data_list_from_structure(
        structure, step_size, element_list, radius
    )
    
    if len(data_list) == 0:
        print(f"Warning: No valid sites found for {name}. Skipping.")
        return {"name": name, "error": "No valid sites"}
    
    # Run inference
    pred_adp_flat = inference_contribution(model, data_list, device, inference_batch)
    
    # Compute predicted adsorption (average over all sites including vacuum)
    # Vacuum sites contribute 0, so we divide by total_sites
    pred_sum = pred_adp_flat.sum()
    pred_avg = pred_sum / len(data_list)  # average over valid sites only
    pred_avg_total = pred_sum / total_sites  # average over all sites (vacuum=0)
    
    print(f"Prediction Summary for {name}:")
    print(f"  Sum of contributions: {pred_sum:.4f}")
    print(f"  Average (valid sites): {pred_avg:.4f}")
    print(f"  Average (all sites): {pred_avg_total:.4f}")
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
        f.write(f"Sum of contributions: {pred_sum:.6f}\n")
        f.write(f"Average (valid sites): {pred_avg:.6f}\n")
        f.write(f"Average (all sites): {pred_avg_total:.6f}\n")
    
    # Save site-level predictions
    site_pred_file = struct_output_dir / "site_predictions.csv"
    with open(site_pred_file, "w") as f:
        f.write("x,y,z,contribution\n")
        for center, pred in zip(center_list, pred_adp_flat):
            f.write(f"{center[0]:.6f},{center[1]:.6f},{center[2]:.6f},{pred:.6f}\n")
    
    # Generate contribution map (pred_adp_flat without negation)
    # Always save to file locally
    section_suffix = f"_section{section:.2f}" if section is not None else ""
    save_name = str(struct_output_dir / f"contribution_map_{projection}{section_suffix}.svg")
    
    try:
        plot_contribution_plotly(
            center_list,
            pred_adp_flat,  # No negation as requested
            lattice_par,
            name=name,
            gridsize=gridsize,
            projection=projection,
            real_space=True,
            title=f"Contribution Map - {name}",
            sigma=sigma,
            average=True,
            save_name=save_name,
            section=section,
            thickness=thickness,
        )
        print(f"Contribution map saved to: {save_name}")
    except Exception as e:
        print(f"Warning: Failed to generate contribution map for {name}: {e}")
    
    # When section is activated, also plot a scatter plot of site centers
    if section is not None:
        try:
            import plotly.graph_objects as go
            from pymatgen.core.lattice import Lattice
            
            # Get projection axes
            proj_dict = {'xy': (0, 1, 2), 'xz': (0, 2, 1), 'yz': (1, 2, 0)}
            i, j, k = proj_dict[projection]
            
            # Convert center_list to fractional coordinates
            lattice = Lattice.from_parameters(*lattice_par)
            centers_array = np.array(center_list)
            frac_coords = lattice.get_fractional_coords(centers_array)
            frac_coords = frac_coords % 1  # Wrap into [0, 1)
            
            # Filter sites near the section plane
            diff = np.abs(frac_coords[:, k] - section)
            mask = np.minimum(diff, 1 - diff) < (thickness / 2)
            frac_filtered = frac_coords[mask]
            
            if len(frac_filtered) > 0:
                # Convert to real space for plotting
                real_positions = frac_filtered @ lattice.matrix
                x_scatter = real_positions[:, i]
                y_scatter = real_positions[:, j]
                
                # Create scatter plot with transparent background
                fig_scatter = go.Figure()
                fig_scatter.add_trace(go.Scatter(
                    x=x_scatter,
                    y=y_scatter,
                    mode='markers',
                    marker=dict(
                        symbol='square',
                        size=6,
                        color='black',
                        line=dict(width=1, color='black'),
                    ),
                    name='Site Centers'
                ))
                
                # Compute axis ranges from unit cell corners
                corners = np.array([
                    [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                    [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]
                ])
                projected = corners @ lattice.matrix
                x_min, x_max = projected[:, i].min(), projected[:, i].max()
                y_min, y_max = projected[:, j].min(), projected[:, j].max()
                
                fig_scatter.update_layout(
                    xaxis=dict(
                        range=[x_min, x_max],
                        showticklabels=False, showgrid=False, zeroline=False, visible=False,
                        scaleanchor="y", scaleratio=1,
                    ),
                    yaxis=dict(
                        range=[y_min, y_max],
                        showticklabels=False, showgrid=False, zeroline=False, visible=False,
                    ),
                    margin=dict(l=0, r=0, t=0, b=0),
                    width=700, height=600,
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                )
                
                scatter_save_name = str(struct_output_dir / f"site_centers_{projection}{section_suffix}.svg")
                fig_scatter.write_image(scatter_save_name)
                print(f"Site centers scatter plot saved to: {scatter_save_name}")
            else:
                print(f"Warning: No sites found in section {section} for scatter plot.")
        except Exception as e:
            print(f"Warning: Failed to generate site centers scatter plot for {name}: {e}")
    
    return {
        "name": name,
        "total_sites": total_sites,
        "valid_sites": len(data_list),
        "pred_sum": float(pred_sum),
        "pred_avg_valid": float(pred_avg),
        "pred_avg_total": float(pred_avg_total),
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
                projection=args.projection,
                gridsize=tuple(args.gridsize),
                sigma=args.sigma,
                section=args.section,
                thickness=args.thickness,
            )
            results.append(result)
        except Exception as e:
            print(f"Error processing {cif_path}: {e}")
            results.append({"name": cif_path.stem, "error": str(e)})
    
    # Save summary results
    summary_file = output_dir / "summary.csv"
    with open(summary_file, "w") as f:
        f.write("name,total_sites,valid_sites,pred_sum,pred_avg_valid,pred_avg_total,error\n")
        for r in results:
            if "error" in r:
                f.write(f"{r['name']},,,,,{r.get('error', '')}\n")
            else:
                f.write(f"{r['name']},{r['total_sites']},{r['valid_sites']},"
                       f"{r['pred_sum']:.6f},{r['pred_avg_valid']:.6f},"
                       f"{r['pred_avg_total']:.6f},\n")
    
    print(f"\n{'='*60}")
    print(f"Processing complete!")
    print(f"Results saved to: {output_dir}")
    print(f"Summary file: {summary_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
