import logging
import time
import math
import numpy as np
import torch
import os
import torch.nn as nn
from pyexpat.model import XML_CQUANT_OPT

from ocpmodels.common.registry import registry
from ocpmodels.common.utils import conditional_grad
from ocpmodels.models.base import BaseModel
from ocpmodels.models.scn.sampling import CalcSpherePoints
from ocpmodels.models.scn.smearing import (
    GaussianSmearing,
    LinearSigmoidSmearing,
    SigmoidSmearing,
    SiLUSmearing,
)

try:
    from e3nn import o3
except ImportError:
    pass

from .gaussian_rbf import GaussianRadialBasisLayer
from torch.nn import Linear
from .edge_rot_mat import init_edge_rot_euler_angles, eulers_to_wigner
from .so3 import (
    CoefficientMappingModule,
    SO3_Embedding,
    SO3_Grid,
    SO3_Rotation,
    SO3_LinearV2
)
from .module_list import ModuleListInfo
from .so2_ops import SO2_Convolution
from .radial_function import RadialFunction
from .layer_norm import (
    EquivariantLayerNormArray, 
    EquivariantLayerNormArraySphericalHarmonics, 
    EquivariantRMSNormArraySphericalHarmonics,
    EquivariantRMSNormArraySphericalHarmonicsV2,
    get_normalization_layer
)
from .transformer_block import (
    SO2EquivariantGraphAttention,
    FeedForwardNetwork,
    TransBlockV2, 
)
from .input_block import EdgeDegreeEmbedding


# Statistics of IS2RE 100K 
_AVG_NUM_NODES  = 77.81317
_AVG_DEGREE     = 23.395238876342773    # IS2RE: 100k, max_radius = 5, max_neighbors = 100


class SinusoidalPositionalEmbedding(nn.Module):
    """Sinusoidal positional embedding for continuous scalar values.
    
    Maps a scalar (e.g. pressure) to a high-dimensional vector using sinusoidal
    frequencies at log-spaced wavelengths, similar to transformer positional encodings.
    This is much more expressive than a plain linear layer for values spanning
    multiple orders of magnitude.
    """
    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0, "Embedding dimension must be even."
        self.dim = dim
        half = dim // 2
        # Log-spaced frequencies
        freq = torch.exp(torch.arange(half, dtype=torch.float32) * -(math.log(10000.0) / half))
        self.register_buffer("freq", freq)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1) or (B,) scalar values
        Returns:
            (B, dim) sinusoidal embedding
        """
        if x.ndim == 2:
            x = x.squeeze(-1)  # (B, 1) -> (B,)
        # (B, half)
        angles = x.unsqueeze(-1) * self.freq.to(x.device, x.dtype)
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


@registry.register_model("equiformer_v2")
class EquiformerV2_OC20(BaseModel):
    """
    Equiformer with graph attention built upon SO(2) convolution and feedforward network built upon S2 activation

    Args:
        use_pbc (bool):         Use periodic boundary conditions
        regress_forces (bool):  Compute forces
        otf_graph (bool):       Compute graph On The Fly (OTF)
        max_neighbors (int):    Maximum number of neighbors per atom
        max_radius (float):     Maximum distance between nieghboring atoms in Angstroms
        max_num_elements (int): Maximum atomic number

        num_layers (int):             Number of layers in the GNN
        sphere_channels (int):        Number of spherical channels (one set per resolution)
        attn_hidden_channels (int): Number of hidden channels used during SO(2) graph attention
        num_heads (int):            Number of attention heads
        attn_alpha_head (int):      Number of channels for alpha vector in each attention head
        attn_value_head (int):      Number of channels for value vector in each attention head
        ffn_hidden_channels (int):  Number of hidden channels used during feedforward network
        norm_type (str):            Type of normalization layer (['layer_norm', 'layer_norm_sh', 'rms_norm_sh'])

        lmax_list (int):              List of maximum degree of the spherical harmonics (1 to 10)
        mmax_list (int):              List of maximum order of the spherical harmonics (0 to lmax)
        grid_resolution (int):        Resolution of SO3_Grid
        
        num_sphere_samples (int):     Number of samples used to approximate the integration of the sphere in the output blocks
        
        edge_channels (int):                Number of channels for the edge invariant features
        use_atom_edge_embedding (bool):     Whether to use atomic embedding along with relative distance for edge scalar features
        share_atom_edge_embedding (bool):   Whether to share `atom_edge_embedding` across all blocks
        use_m_share_rad (bool):             Whether all m components within a type-L vector of one channel share radial function weights
        distance_function ("gaussian", "sigmoid", "linearsigmoid", "silu"):  Basis function used for distances
        
        attn_activation (str):      Type of activation function for SO(2) graph attention
        use_s2_act_attn (bool):     Whether to use attention after S2 activation. Otherwise, use the same attention as Equiformer
        use_attn_renorm (bool):     Whether to re-normalize attention weights
        ffn_activation (str):       Type of activation function for feedforward network
        use_gate_act (bool):        If `True`, use gate activation. Otherwise, use S2 activation
        use_grid_mlp (bool):        If `True`, use projecting to grids and performing MLPs for FFNs. 
        use_sep_s2_act (bool):      If `True`, use separable S2 activation when `use_gate_act` is False.

        alpha_drop (float):         Dropout rate for attention weights
        drop_path_rate (float):     Drop path rate
        proj_drop (float):          Dropout rate for outputs of attention and FFN in Transformer blocks

        weight_init (str):          ['normal', 'uniform'] initialization of weights of linear layers except those in radial functions
        
        # --- Unified hyperparameters (merged from adj version) ---
        direct_ffn (bool):          If True, FFN operates directly on grid features without SO3_Linear wrapping.
                                    This reduces parameters and may improve generalization for some tasks.
                                    When True, energy_block outputs sphere_channels and uses a linear projection to num_targets.
        sort_edges (bool):          If True, sort edges by distance and keep closest max_neighbors for each node.
                                    This ensures deterministic neighbor selection.
        envelope_cutoff (float):    Cutoff for polynomial envelope function in attention. None to disable.
                                    When enabled, attention weights are mixed with distance-based envelope.
        avg_degree (float):         Average degree for EdgeDegreeEmbedding rescaling. None uses default (_AVG_DEGREE).
        energy_scale (float):       Scale factor for energy output. None uses default (_AVG_NUM_NODES).
    """
    def __init__(
        self,
        num_atoms,      # not used
        bond_feat_dim,  # not used
        num_targets,    # not used
        use_pbc=True,
        regress_forces=True,
        otf_graph=True,
        max_neighbors=500,
        max_radius=5.0,
        max_num_elements=90,

        num_layers=12,
        sphere_channels=128,
        attn_hidden_channels=128,
        num_heads=8,
        attn_alpha_channels=32,
        attn_value_channels=16,
        ffn_hidden_channels=512,
        
        norm_type='rms_norm_sh',
        
        lmax_list=[6],
        mmax_list=[2],
        grid_resolution=None, 

        num_sphere_samples=128,

        edge_channels=128,
        use_atom_edge_embedding=True, 
        share_atom_edge_embedding=False,
        use_m_share_rad=False,
        distance_function="gaussian",
        num_distance_basis=512, 

        attn_activation='scaled_silu',
        use_s2_act_attn=False, 
        use_attn_renorm=True,
        ffn_activation='scaled_silu',
        use_gate_act=False,
        use_grid_mlp=False, 
        use_sep_s2_act=True,

        alpha_drop=0.1,
        drop_path_rate=0.05, 
        proj_drop=0.0, 

        weight_init='normal',
        
        # --- Unified hyperparameters ---
        direct_ffn=False,           # If True, FFN without SO3_Linear wrapper (grid-level MLP)
        sort_edges=False,           # If True, sort edges by distance
        envelope_cutoff=None,       # Envelope cutoff, None to disable
        avg_degree=None,            # Override _AVG_DEGREE if not None
        energy_scale=None,          # Override _AVG_NUM_NODES if not None
        
        # Legacy parameter aliases for backward compatibility
        env_cutoff=None,            # Alias for envelope_cutoff
        use_uma_grid_mlp=None,      # Alias for direct_ffn
        num_global_features=0,      # Global features dimension
        isothermal=False,           # Accepted but unused here (convenience for passing full config dict)
    ):
        super().__init__()
        
        # Handle legacy parameter aliases
        if env_cutoff is not None and envelope_cutoff is None:
            envelope_cutoff = env_cutoff
        if use_uma_grid_mlp is not None and not direct_ffn:
            direct_ffn = use_uma_grid_mlp

        self.use_pbc = use_pbc
        self.regress_forces = regress_forces
        self.otf_graph = otf_graph
        self.max_neighbors = max_neighbors
        self.max_radius = max_radius
        self.cutoff = max_radius
        self.max_num_elements = max_num_elements

        self.num_layers = num_layers
        self.sphere_channels = sphere_channels
        self.attn_hidden_channels = attn_hidden_channels
        self.num_heads = num_heads
        self.attn_alpha_channels = attn_alpha_channels
        self.attn_value_channels = attn_value_channels
        self.ffn_hidden_channels = ffn_hidden_channels
        self.norm_type = norm_type
        
        self.lmax_list = lmax_list
        self.mmax_list = mmax_list
        self.grid_resolution = grid_resolution

        self.num_sphere_samples = num_sphere_samples

        self.edge_channels = edge_channels
        self.use_atom_edge_embedding = use_atom_edge_embedding 
        self.share_atom_edge_embedding = share_atom_edge_embedding
        
        self.num_targets = num_targets
        
        if self.share_atom_edge_embedding:
            assert self.use_atom_edge_embedding
            self.block_use_atom_edge_embedding = False
        else:
            self.block_use_atom_edge_embedding = self.use_atom_edge_embedding
        self.use_m_share_rad = use_m_share_rad
        self.distance_function = distance_function
        self.num_distance_basis = num_distance_basis

        self.attn_activation = attn_activation
        self.use_s2_act_attn = use_s2_act_attn
        self.use_attn_renorm = use_attn_renorm
        self.ffn_activation = ffn_activation
        self.use_gate_act = use_gate_act
        self.use_grid_mlp = use_grid_mlp
        self.use_sep_s2_act = use_sep_s2_act

        self.num_global_features = num_global_features
        if self.num_global_features > 0:
            # MLP encoder for continuous global features (e.g. pressure).
            # We feed log(P) directly (post z-score normalization in forward),
            # avoiding the SinusoidalPositionalEmbedding aliasing that previously
            # made very low pressures (e.g. log(1e-5)=-11.5 wrapping past 4π in
            # the freq=1 dimension) collapse onto the 1 Bar embedding.
            C = self.sphere_channels
            self.global_proj = nn.Sequential(
                nn.Linear(self.num_global_features, C),
                nn.SiLU(),
                nn.Linear(C, C),
                nn.SiLU(),
                nn.Linear(C, C),
            )
            # Zero-init last linear so that global feature contribution starts at
            # exactly zero. Lets the network *gradually* learn to use the
            # global condition.
            nn.init.zeros_(self.global_proj[-1].weight)
            nn.init.zeros_(self.global_proj[-1].bias)
            # Z-score normalization buffers for log(global_attr).
            # Filled by the training script once train-set statistics are known;
            # default (0, 1) means no normalization.
            self.register_buffer(
                "log_global_mean",
                torch.zeros(self.num_global_features),
                persistent=True,
            )
            self.register_buffer(
                "log_global_std",
                torch.ones(self.num_global_features),
                persistent=True,
            )
        
        self.alpha_drop = alpha_drop
        self.drop_path_rate = drop_path_rate
        self.proj_drop = proj_drop
        
        # Unified hyperparameters
        self.direct_ffn = direct_ffn
        self.sort_edges = sort_edges
        self.envelope_cutoff = envelope_cutoff
        self.avg_degree = avg_degree if avg_degree is not None else _AVG_DEGREE
        self.energy_scale = energy_scale if energy_scale is not None else _AVG_NUM_NODES

        self.weight_init = weight_init
        assert self.weight_init in ['normal', 'uniform']

        self.device = 'cpu' #torch.cuda.current_device()

        self.grad_forces = False
        self.num_resolutions = len(self.lmax_list)
        self.sphere_channels_all = self.num_resolutions * self.sphere_channels
        
        # Weights for message initialization
        self.sphere_embedding = nn.Embedding(self.max_num_elements, self.sphere_channels_all)
        
        # Initialize the function used to measure the distances between atoms
        assert self.distance_function in [
            'gaussian',
        ]
        if self.distance_function == 'gaussian':
            self.distance_expansion = GaussianSmearing(
                0.0,
                self.cutoff,
                self.num_distance_basis,  
                2.0,
            )
            #self.distance_expansion = GaussianRadialBasisLayer(num_basis=self.num_distance_basis, cutoff=self.max_radius)
        else:
            raise ValueError
        
        # Initialize the sizes of radial functions (input channels and 2 hidden channels)
        self.edge_channels_list = [int(self.distance_expansion.num_output)] + [self.edge_channels] * 2

        # Initialize atom edge embedding
        if self.share_atom_edge_embedding and self.use_atom_edge_embedding:
            self.source_embedding = nn.Embedding(self.max_num_elements, self.edge_channels_list[-1])
            self.target_embedding = nn.Embedding(self.max_num_elements, self.edge_channels_list[-1])
            self.edge_channels_list[0] = self.edge_channels_list[0] + 2 * self.edge_channels_list[-1]
        else:
            self.source_embedding, self.target_embedding = None, None
        
        # Initialize the module that compute WignerD matrices and other values for spherical harmonic calculations
        self.SO3_rotation = nn.ModuleList()
        for i in range(self.num_resolutions):
            self.SO3_rotation.append(SO3_Rotation(self.lmax_list[i]))

        # Initialize conversion between degree l and order m layouts
        self.mappingReduced = CoefficientMappingModule(self.lmax_list, self.mmax_list)

        # Initialize the transformations between spherical and grid representations
        self.SO3_grid = ModuleListInfo('({}, {})'.format(max(self.lmax_list), max(self.lmax_list)))
        for l in range(max(self.lmax_list) + 1):
            SO3_m_grid = nn.ModuleList()
            for m in range(max(self.lmax_list) + 1):
                SO3_m_grid.append(
                    SO3_Grid(
                        l, 
                        m, 
                        resolution=self.grid_resolution, 
                        normalization='component'
                    )
                )
            self.SO3_grid.append(SO3_m_grid)

        Jd_list = torch.load(os.path.join(os.path.dirname(__file__), "Jd.pt"))
        for l in range(max(self.lmax_list) + 1):
            self.register_buffer(f"Jd_{l}", Jd_list[l], persistent=False)

        # Edge-degree embedding
        self.edge_degree_embedding = EdgeDegreeEmbedding(
            self.sphere_channels,
            self.lmax_list,
            self.mmax_list,
            self.SO3_rotation,
            self.mappingReduced,
            self.max_num_elements,
            self.edge_channels_list,
            self.block_use_atom_edge_embedding,
            rescale_factor=self.avg_degree
        )

        # Initialize the blocks for each layer of EquiformerV2
        self.blocks = nn.ModuleList()
        for i in range(self.num_layers):
            block = TransBlockV2(
                sphere_channels=self.sphere_channels,
                attn_hidden_channels=self.attn_hidden_channels,
                num_heads=self.num_heads,
                attn_alpha_channels=self.attn_alpha_channels,
                attn_value_channels=self.attn_value_channels,
                ffn_hidden_channels=self.ffn_hidden_channels,
                output_channels=self.sphere_channels, 
                lmax_list=self.lmax_list,
                mmax_list=self.mmax_list,
                SO3_rotation=self.SO3_rotation,
                mappingReduced=self.mappingReduced,
                SO3_grid=self.SO3_grid,
                max_num_elements=self.max_num_elements,
                edge_channels_list=self.edge_channels_list,
                use_atom_edge_embedding=self.block_use_atom_edge_embedding,
                use_m_share_rad=self.use_m_share_rad,
                attn_activation=self.attn_activation,
                use_s2_act_attn=self.use_s2_act_attn,
                use_attn_renorm=self.use_attn_renorm,
                ffn_activation=self.ffn_activation,
                use_gate_act=self.use_gate_act,
                use_grid_mlp=self.use_grid_mlp,
                use_sep_s2_act=self.use_sep_s2_act,
                direct_ffn=self.direct_ffn,
                norm_type=self.norm_type,
                alpha_drop=self.alpha_drop, 
                drop_path_rate=self.drop_path_rate,
                proj_drop=self.proj_drop,
                envelope_cutoff=self.envelope_cutoff,
            )
            self.blocks.append(block)

        
        # Output blocks for energy and forces
        self.norm = get_normalization_layer(self.norm_type, lmax=max(self.lmax_list), num_channels=self.sphere_channels)
        
        # Energy block: when direct_ffn=True, output sphere_channels (same as use_uma_grid_mlp in adj)
        # then use 2-layer MLP to project to num_targets; otherwise output num_targets directly via SO3_Linear
        if self.direct_ffn:
            self.energy_block = FeedForwardNetwork(
                sphere_channels=self.sphere_channels,
                hidden_channels=self.ffn_hidden_channels, 
                output_channels=self.sphere_channels,  # direct_ffn: keep sphere_channels
                lmax_list=self.lmax_list,
                mmax_list=self.mmax_list,
                SO3_grid=self.SO3_grid,  
                activation=self.ffn_activation,
                use_gate_act=self.use_gate_act,
                use_grid_mlp=self.use_grid_mlp,
                use_sep_s2_act=self.use_sep_s2_act,
                direct_ffn=True,
            )
            # 2-layer MLP with SiLU (matching equiformer_v2_adj's use_uma_grid_mlp energy_head)
            self.energy_head = nn.Sequential(
                nn.Linear(self.sphere_channels, self.ffn_hidden_channels, bias=True),
                nn.SiLU(),
                nn.Linear(self.ffn_hidden_channels, self.num_targets, bias=True),
            )
        else:
            self.energy_block = FeedForwardNetwork(
                sphere_channels=self.sphere_channels,
                hidden_channels=self.ffn_hidden_channels, 
                output_channels=self.num_targets,
                lmax_list=self.lmax_list,
                mmax_list=self.mmax_list,
                SO3_grid=self.SO3_grid,  
                activation=self.ffn_activation,
                use_gate_act=self.use_gate_act,
                use_grid_mlp=self.use_grid_mlp,
                use_sep_s2_act=self.use_sep_s2_act,
                direct_ffn=False,
            )
            self.energy_head = None
            
        if self.regress_forces:
            self.force_block = SO2EquivariantGraphAttention(
                sphere_channels=self.sphere_channels,
                hidden_channels=self.attn_hidden_channels,
                num_heads=self.num_heads, 
                attn_alpha_channels=self.attn_alpha_channels,
                attn_value_channels=self.attn_value_channels, 
                output_channels=1,
                lmax_list=self.lmax_list,
                mmax_list=self.mmax_list,
                SO3_rotation=self.SO3_rotation, 
                mappingReduced=self.mappingReduced, 
                SO3_grid=self.SO3_grid, 
                max_num_elements=self.max_num_elements,
                edge_channels_list=self.edge_channels_list,
                use_atom_edge_embedding=self.block_use_atom_edge_embedding, 
                use_m_share_rad=self.use_m_share_rad,
                activation=self.attn_activation, 
                use_s2_act_attn=self.use_s2_act_attn, 
                use_attn_renorm=self.use_attn_renorm,
                use_gate_act=self.use_gate_act,
                use_sep_s2_act=self.use_sep_s2_act,
                alpha_drop=0.0,
                env_cutoff=self.envelope_cutoff,
            )
            
        self.apply(self._init_weights)
        self.apply(self._uniform_init_rad_func_linear_weights)


    def generate_graph(
        self,
        data,
        cutoff=None,
        max_neighbors=None,
        use_pbc=None,
        otf_graph=None,
    ):
        """
        Graph generation with optional edge sorting by distance.
        When sort_edges=True, neighbors are sorted by distance and truncated to max_neighbors.
        """
        # Call parent's generate_graph
        result = super().generate_graph(
            data,
            cutoff=cutoff,
            max_neighbors=max_neighbors,
            use_pbc=use_pbc,
            otf_graph=otf_graph,
        )
        
        # If not sorting edges, return as-is
        if not self.sort_edges:
            return result
            
        edge_index, edge_dist, distance_vec, cell_offsets, cell_offset_distances, neighbors = result
        
        # Sort edges by distance and keep top max_neighbors for each target node
        max_n = max_neighbors if max_neighbors is not None else self.max_neighbors
        edge_index, edge_dist, distance_vec, cell_offsets, cell_offset_distances = \
            self._sort_and_truncate_edges(
                edge_index, edge_dist, distance_vec, cell_offsets, cell_offset_distances, max_n
            )
        
        # Recompute neighbors after truncation
        from ocpmodels.common.utils import compute_neighbors
        neighbors = compute_neighbors(data, edge_index)

        return (
            edge_index,
            edge_dist,
            distance_vec,
            cell_offsets,
            cell_offset_distances,
            neighbors,
        )
    
    def _sort_and_truncate_edges(
        self,
        edge_index,
        edge_dist,
        distance_vec,
        cell_offsets,
        cell_offset_distances,
        max_neighbors
    ):
        """
        Sort edges by distance for each target node and keep only the closest max_neighbors.
        """
        if edge_index.numel() == 0:
            return edge_index, edge_dist, distance_vec, cell_offsets, cell_offset_distances
            
        target_nodes = edge_index[1]  # i in (j, i) - target node receives message
        
        # Create a sorting key: primary by target node, secondary by distance
        max_dist = edge_dist.max().item() + 1.0
        sort_key = target_nodes.float() * max_dist + edge_dist
        
        # Sort all edges by this key
        sorted_indices = torch.argsort(sort_key)
        
        # Apply sorting
        edge_index = edge_index[:, sorted_indices]
        edge_dist = edge_dist[sorted_indices]
        distance_vec = distance_vec[sorted_indices]
        cell_offsets = cell_offsets[sorted_indices]
        cell_offset_distances = cell_offset_distances[sorted_indices]
        target_nodes = edge_index[1]
        
        # Count edges per target node and create mask to keep only first max_neighbors
        if max_neighbors > 0:
            ones = torch.ones(edge_index.shape[1], dtype=torch.long, device=edge_index.device)
            
            # Detect boundaries where target node changes
            boundaries = torch.zeros(edge_index.shape[1], dtype=torch.bool, device=edge_index.device)
            boundaries[0] = True
            boundaries[1:] = target_nodes[1:] != target_nodes[:-1]
            
            # Cumulative sum of ones, reset at boundaries
            cumsum = torch.cumsum(ones, dim=0)
            boundary_indices = torch.where(boundaries)[0]
            cumsum_at_boundary = cumsum[boundary_indices]
            
            # For each edge, find which boundary group it belongs to
            edge_group = torch.searchsorted(boundary_indices, torch.arange(edge_index.shape[1], device=edge_index.device), right=True) - 1
            edge_group = edge_group.clamp(min=0)
            
            # Position within group
            edge_position = cumsum - cumsum_at_boundary[edge_group]
            
            # Keep edges where position < max_neighbors
            keep_mask = edge_position < max_neighbors
            
            edge_index = edge_index[:, keep_mask]
            edge_dist = edge_dist[keep_mask]
            distance_vec = distance_vec[keep_mask]
            cell_offsets = cell_offsets[keep_mask]
            cell_offset_distances = cell_offset_distances[keep_mask]
        
        return edge_index, edge_dist, distance_vec, cell_offsets, cell_offset_distances


    @conditional_grad(torch.enable_grad())
    def forward(self, data):
        # self.batch_size = len(data.natoms)
        self.dtype = data.pos.dtype
        self.device = data.pos.device

        atomic_numbers = data.atomic_numbers.long()
        num_atoms = len(atomic_numbers)
        pos = data.pos

        (
            edge_index,
            edge_distance,
            edge_distance_vec,
            cell_offsets,
            _,  # cell offset distances
            neighbors,
        ) = self.generate_graph(data)

        ###############################################################
        # Initialize data structures
        ###############################################################

        # Compute 3x3 rotation matrix per edge
        self._init_edge_rot_mat(
            data, edge_index, edge_distance_vec
        )
        
        ###############################################################
        # Initialize node embeddings
        ###############################################################

        # Init per node representations using an atomic number based embedding
        offset = 0
        x = SO3_Embedding(
            num_atoms,
            self.lmax_list,
            self.sphere_channels,
            self.device,
            self.dtype,
        )
        
        # print(torch.sum(x.embedding))

        offset_res = 0
        offset = 0
        # Initialize the l = 0, m = 0 coefficients for each resolution
        for i in range(self.num_resolutions):
            if self.num_resolutions == 1:
                x.embedding[:, offset_res, :] = self.sphere_embedding(atomic_numbers)
            else:
                x.embedding[:, offset_res, :] = self.sphere_embedding(
                    atomic_numbers
                    )[:, offset : offset + self.sphere_channels]
            offset = offset + self.sphere_channels
            offset_res = offset_res + int((self.lmax_list[i] + 1) ** 2)

        # Edge encoding (distance and atom edge)
        edge_distance_raw = edge_distance.clone()
        edge_distance = self.distance_expansion(edge_distance)
        if self.share_atom_edge_embedding and self.use_atom_edge_embedding:
            source_element = atomic_numbers[edge_index[0]]  # Source atom atomic number
            target_element = atomic_numbers[edge_index[1]]  # Target atom atomic number
            source_embedding = self.source_embedding(source_element)
            target_embedding = self.target_embedding(target_element)
            edge_distance = torch.cat((edge_distance, source_embedding, target_embedding), dim=1)

        ###############################################################
        # Global Feature Injection (UMA Style)
        # Inject BEFORE edge-degree embedding so the initial
        # neighbour aggregation already sees the global condition.
        # Ref: escn_md.py L487-488 (before edge_degree_embedding)
        ###############################################################
        global_emb_nodes = None
        if hasattr(self, "num_global_features") and self.num_global_features > 0 and hasattr(data, 'global_attr'):
            global_attr = data.global_attr
            # Log-transform: pressure values span orders of magnitude (e.g.
            # 1e-5 to 1 bar). Log compresses them to a roughly linear range.
            global_attr = torch.log(global_attr.clamp(min=1e-8))
            # Z-score normalize using buffers computed from the training set.
            # This keeps MLP inputs in a numerically healthy range and removes
            # the periodic-wrap pathology of the previous SinusoidalPosEmb.
            mean = self.log_global_mean.to(global_attr.device, global_attr.dtype)
            std = self.log_global_std.to(global_attr.device, global_attr.dtype)
            global_attr = (global_attr - mean) / std.clamp(min=1e-8)
            # Project global features: (B, num_global) -> (B, sphere_channels)
            global_emb = self.global_proj(global_attr)
            # Broadcast to nodes: (B, C) -> (num_nodes, C)
            global_emb_nodes = global_emb[data.batch]

            # Diagnostic: store embedding norm for external logging
            self._last_global_emb_norm = global_emb.detach().norm().item()
            
            # Initial injection (UMA Step 1) — into L=0 only
            x.embedding[:, 0, :] = x.embedding[:, 0, :] + global_emb_nodes

        # Edge-degree embedding
        edge_degree = self.edge_degree_embedding(
            atomic_numbers,
            edge_distance,
            edge_index)
        x.embedding = x.embedding + edge_degree.embedding

        ###############################################################
        # Update spherical node embeddings
        ###############################################################

        for i in range(self.num_layers):
            x = self.blocks[i](
                x,                  # SO3_Embedding
                atomic_numbers,
                edge_distance,
                edge_index,
                batch=data.batch,    # for GraphDropPath
                edge_distance_raw=edge_distance_raw,
                sys_node_embedding=global_emb_nodes,  # UMA-style per-layer injection
            )

        # Final layer norm
        x.embedding = self.norm(x.embedding)

        ###############################################################
        # Energy estimation
        ###############################################################
        node_energy = self.energy_block(x) 
        if self.energy_head is not None:
            # direct_ffn mode: use 2-layer MLP (matching equiformer_v2_adj use_uma_grid_mlp)
            node_energy_scalar = self.energy_head(
                node_energy.embedding.narrow(1, 0, 1).squeeze(1)
            )  # (N, num_targets)
            if self.num_targets == 1:
                node_energy = node_energy_scalar.view(-1, 1, 1)
            else:
                node_energy = node_energy_scalar.unsqueeze(1)  # (N, 1, num_targets)
        else:
            node_energy = node_energy.embedding.narrow(1, 0, 1)  # Take l=0 coefficients
            
        energy = None
        if self.num_targets == 1:
            energy = torch.zeros(len(data.natoms), device=node_energy.device, dtype=node_energy.dtype)
            energy.index_add_(0, data.batch, node_energy.view(-1))
        else:
            energy = torch.zeros((len(data.natoms), self.num_targets), device=node_energy.device, dtype=node_energy.dtype)
            energy.index_add_(0, data.batch, node_energy.squeeze(1))
        
        # Scale energy (use energy_scale from config)
        energy = energy / self.energy_scale

        ###############################################################
        # Force estimation
        ###############################################################
        if self.regress_forces:
            forces = self.force_block(x,
                atomic_numbers,
                edge_distance,
                edge_index)
            forces = forces.embedding.narrow(1, 1, 3)
            forces = forces.view(-1, 3)            
            
        if not self.regress_forces:
            return energy
        else:
            return energy, forces


    # Initialize the edge rotation matrics
    def _init_edge_rot_mat(self, data, edge_index, edge_distance_vec):
        # Use UMA's direct Euler angle calculation instead of 3x3 matrix
        # This avoids numerical errors from Gram-Schmidt orthogonalization
        
        # Get Jd buffers with correct dtype
        Jd_buffers = [
            getattr(self, f"Jd_{l}").type(edge_distance_vec.dtype)
            for l in range(max(self.lmax_list) + 1)
        ]
        
        # Calculate Euler angles directly from edge vectors (UMA method)
        euler_angles = init_edge_rot_euler_angles(edge_distance_vec)
        
        # Compute Wigner-D matrices for each resolution
        # Note: We need to set wigner for each SO3_rotation module
        for i in range(self.num_resolutions):
            # Generate Wigner matrix for this resolution's lmax
            wigner = eulers_to_wigner(
                euler_angles,
                0,
                self.lmax_list[i],
                Jd_buffers,
            )
            wigner_inv = torch.transpose(wigner, 1, 2).contiguous()
            
            # Set the wigner matrices directly (bypassing the 3x3 rotation matrix)
            self.SO3_rotation[i].wigner = wigner.detach()
            self.SO3_rotation[i].wigner_inv = wigner_inv.detach()
            self.SO3_rotation[i].device = wigner.device
            self.SO3_rotation[i].dtype = wigner.dtype
        
        # Return a dummy value since the original interface expects a return
        # But we've already set the wigner matrices directly in SO3_rotation
        return None
        

    @property
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


    def _init_weights(self, m):
        if (isinstance(m, torch.nn.Linear)
            or isinstance(m, SO3_LinearV2)
        ):
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
            if self.weight_init == 'normal':
                std = 1 / math.sqrt(m.in_features)
                torch.nn.init.normal_(m.weight, 0, std)

        elif isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)

    
    def _uniform_init_rad_func_linear_weights(self, m):
        if (isinstance(m, RadialFunction)):
            m.apply(self._uniform_init_linear_weights)


    def _uniform_init_linear_weights(self, m):
        if isinstance(m, torch.nn.Linear):
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
            std = 1 / math.sqrt(m.in_features)
            torch.nn.init.uniform_(m.weight, -std, std)

    
    @torch.jit.ignore
    def no_weight_decay(self):
        no_wd_list = []
        named_parameters_list = [name for name, _ in self.named_parameters()]
        for module_name, module in self.named_modules():
            if (isinstance(module, torch.nn.Linear) 
                or isinstance(module, SO3_LinearV2)
                or isinstance(module, torch.nn.LayerNorm)
                or isinstance(module, EquivariantLayerNormArray)
                or isinstance(module, EquivariantLayerNormArraySphericalHarmonics)
                or isinstance(module, EquivariantRMSNormArraySphericalHarmonics)
                or isinstance(module, EquivariantRMSNormArraySphericalHarmonicsV2)
                or isinstance(module, GaussianRadialBasisLayer)):
                for parameter_name, _ in module.named_parameters():
                    if (isinstance(module, torch.nn.Linear)
                        or isinstance(module, SO3_LinearV2)
                    ):
                        if 'weight' in parameter_name:
                            continue
                    global_parameter_name = module_name + '.' + parameter_name
                    assert global_parameter_name in named_parameters_list
                    no_wd_list.append(global_parameter_name)
        return set(no_wd_list)