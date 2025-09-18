# X(3)MAT

## Overview

X(3)MAT is a 3-D periodic space sampling method, which decomposes large nanoporous structures (e.g., zeolites, MOFs, and COFs) into local geometrical sites for combined property prediction and contribution quantification of each site. This approach enables an interpretation of how the prediction works while allowing the accurate identification of significant local sites that influence the target properties (e.g., gas storage, separation, and electrical conduction). To learn more about X(3)mat, see our arXiv paper at: https://doi.org/xxx.

![X(3)MAT Scheme](figures/scheme.png)

## Directory structure
+ **benchmarks**: Scripts for the training / data processing of the 1D / 2D energy histogram, presistent homology and 3D energy voxels methods
+ **scripts**: The training / data processing / figure reproduce scripts for the methods
+ **data**: The folder contains the raw data and the datasets
+ **figures**: The figures 
+ **checkpoints**: The model checkpoints used for reproducing the figures and output in different appications.

## Enviroment setup

1. Download and extract the `checkponts` folder from 10.5281/zenodo.17151796

2. Download and extract the `data` folder from 10.5281/zenodo.17151822

3. Set up of the OCP models library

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


4. Other libaries:
    ```sh
    pip install jupyterlab swanlab networkx numpy accelerate ase networkx pymatgen pandas lmdb e3nn opt-einsum opt-einsum-fx scikit-learn pymatgen-analysis-diffusion plotly kaleido torch_geometric "pydantic>=2" "torchdata==0.8.0" 
    ```

5. These libraies should be download accroding to your pytorch&CUDA version:
    ```
    pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv dgl
    ```

## Usage & Scripts illustration
`scripts/process_zeolite.ipynb`: Process the zeolite data into dataset

`scripts/process_mof.ipynb`: Process the mof data into dataset

`scripts/x3mat_{task_name}.py`: Training script of the E3MAT use in one of the task in {zeolite N2 adosprtion, MOF N2 adsorption, MOF N2+CO2 mix adsorption, QMOF BandGap}. This should be launched by `accelerate launch scripts/x3mat_{task_name}.py`. The default parameter takes up 96G*2 GPU memory (H20 * 2)

`scripts/x3mat_{task_name}_single_gpu.py`: Single GPU training script of the E3MAT use in one of the task in {zeolite N2 adosprtion, MOF N2 adsorption, MOF N2+CO2 mix adsorption, QMOF BandGap}. This should be launched by 

`scripts/{task_name}_parity_plot.py`: Script for Reproducing the parity plots for zeolite&MOF notrigen adosprtion, MOF mix adsorption and QMOF band gap prodiction tasks 

`scripts/dataset_distri.ipynb`: The script for showing the target distribution of the dataset in our datasets

`scripts/loss_compare.ipynb`: Loss comparation between different methods

`scripts/utils.py`: Functions used for sampling, analysising the strcuture and data, and drawing the figures

`scripts/data.py`: The dataset used in the methods.

### Example Applications

`scripts/produce_contribution_map_conductivity.ipynb` The notebook for producing the contribution map of conductivity, help understanding the charge transport pathway  in the MOF


`scripts/produce_contribution_map_mix_adsroption.ipynb` The notebook for producing the contribution map of CO2/N2/Seletivity, help understanding where is the strong CO2 seletive site in the structure

`scripts/summarize_strong_sites.ipynb` The notebook for generating the top N2 adsorption sites in the CoRE MOF dataset.

