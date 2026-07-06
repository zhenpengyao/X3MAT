# X(3)MAT

## Overview

X(3)MAT is a 3-D periodic space sampling method, which decomposes large nanoporous structures (e.g., zeolites, MOFs, and COFs) into local geometrical sites for combined property prediction and contribution quantification of each site. This approach enables an interpretation of how the prediction works while allowing the accurate identification of significant local sites that influence the target properties (e.g., gas storage, separation, and electrical conduction). To learn more about X(3)mat, see our arXiv paper at: https://doi.org/10.48550/arXiv.2509.15908.

![X(3)MAT Scheme](figures/scheme.png)

## Directory structure
+ **benchmarks**: Scripts for the training / data processing of the 1D / 2D energy histogram, presistent homology and 3D energy voxels methods
+ **scripts**: The training / data processing / figure reproduce scripts for the methods
+ **data**: The folder contains the raw data and the datasets
+ **figures**: The figures 
+ **checkpoints**: The model checkpoints used for reproducing the figures and output in different appications.

## Enviroment setup

1. Download and extract the `checkponts` folder from https://zenodo.org/records/20050198.

2. Download and extract the `data` folder from https://zenodo.org/records/20050356.

3. Install the libaries:
    ```sh
    conda env create -f environment.yaml
    ```

    Noted that these libraries should be download at the specific versions accroding to your pytorch&CUDA version:
    
    `pyg_lib` `torch_scatter` `torch_sparse` `torch_cluster` `torch_spline_conv` `dgl`
    

4. Set up of the OCP models library

    First clone the library.
    ```sh
    git clone https://github.com/irumeria/fairchem.git
    ```
    ```sh
    cd fairchem
    ```
    ```sh
    git checkout f83d150b5fcb940b814f25043fb00914945b8708
    ```
    Then, alter the code.
    ```sh
    UTILS_FILE="ocpmodels/common/utils.py"

    sed -i '/registry\.register("imports_setup", True)/i\        import nets\n        import oc20.trainer' "$UTILS_FILE"
    ```
    Install the ocp library.
    ```sh
    python -m pip install -e .
    ```

## Usage & Scripts illustration
`scripts/prepare_gas_adsorption_site_dataset.py`: Prepare site-level datasets for zeolite N2 adsorption, MOF N2 adsorption, and MOF CO2/N2 separation.

`scripts/prepare_bandgap_site_dataset.py`: Prepare the QMOF bandgap site-level dataset.

`scripts/train_x3mat_gas_adsorption.py`: Train X(3)MAT for zeolite N2 adsorption, MOF N2 adsorption, and MOF CO2/N2 separation.

`scripts/train_x3mat_gas_isotherm.py`: Train the X(3)MAT gas adsorption isotherm model.

`scripts/train_x3mat_bandgap.py`: Train X(3)MAT for QMOF bandgap prediction.

`scripts/plot_n2_adsorption_parity.py`: Reproduce the MOF N2 adsorption parity plot.

`scripts/plot_co2_n2_separation_parity.py`: Reproduce the MOF CO2/N2 separation parity plots.

`scripts/plot_zeolite_n2_adsorption_parity.py`: Reproduce the zeolite N2 adsorption parity plot.

`scripts/plot_bandgap_parity.py`: Reproduce the QMOF bandgap parity plot.

`scripts/plot_dataset_distributions.ipynb`: Show target distributions for the datasets.

`scripts/plot_qmof_data_efficiency.ipynb`: Compare QMOF bandgap performance with different training-set sizes.

`scripts/utils.py`: Functions used for sampling, analyzing structures and data, and drawing figures.

`scripts/data.py`: The dataset used in the methods.

### Example Applications

`scripts/generate_site_contribution_maps.py`: Generate site-resolved contribution maps from trained X(3)MAT checkpoints.

`scripts/predict_co2_n2_selectivity.py`: Predict CO2/N2 adsorption and selectivity from a trained dual-gas model.

`scripts/compute_gcmc_adsorption_density.py`: Utilities for extracting local gas density from GCMC adsorption movies.

`scripts/plot_conductive_site_contribution_maps.ipynb`: Produce contribution maps for conductive sites and charge-transport pathways in MOFs.


`scripts/plot_co2_n2_separation_contribution_maps.ipynb`: Produce contribution maps for CO2 adsorption, N2 adsorption, and CO2/N2 selectivity.

`scripts/summarize_n2_adsorption_strong_sites.ipynb`: Generate the top N2 adsorption sites in the CoRE MOF dataset.
