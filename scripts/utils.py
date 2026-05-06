import numpy as np
from pymatgen.core.structure import Structure
from tqdm import tqdm
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from ase.io import read
import numpy as np
from ase import Atoms
import torch
from pymatgen.optimization.neighbors import find_points_in_spheres
from pymatgen.core.lattice import Lattice
import networkx as nx
import scipy.ndimage  

def get_evenly_spaced_points(structure: Structure, gap: float) -> list:
    
    lattice = structure.lattice.matrix
    lengths = structure.lattice.abc
    
    # Calculate the number of points per axis based on the gap
    # Ensure at least 1 point per axis
    num_points_per_axis = [max(1, int(length / gap)) for length in lengths]
    
    # Generate grid points in fractional coordinates
    grid_points = [np.linspace(0, 1, num, endpoint=False) for num in num_points_per_axis]
    fractional_coords = np.array(np.meshgrid(*grid_points)).T.reshape(-1, 3)
    
    # Convert fractional coordinates to Cartesian coordinates
    cartesian_coords = np.dot(fractional_coords, lattice)
    
    return cartesian_coords.tolist()

def get_evenly_spaced_points_ase(structure: Atoms, gap: float) -> list:
    
    lattice = structure.cell.array
    lengths = structure.cell.cellpar()[0:3]
    
    # Calculate the number of points per axis based on the gap
    num_points_per_axis = [max(1, int(length / gap)) for length in lengths]
    
    # Generate grid points in fractional coordinates
    grid_points = [np.linspace(0, 1, num, endpoint=False) for num in num_points_per_axis]
    fractional_coords = np.array(np.meshgrid(*grid_points)).T.reshape(-1, 3)
    
    # Convert fractional coordinates to Cartesian coordinates
    cartesian_coords = np.dot(fractional_coords, lattice)
    
    return cartesian_coords.tolist()

def get_rattle_points(structure: Structure, gap: float, amplitude: float = 1.0) -> list:
    
    lattice = structure.lattice
    
    # Step 1: Generate evenly spaced grid points (in Cartesian)
    grid_points = np.array(get_evenly_spaced_points(structure, gap))
    
    # Step 2: Sample a single random displacement uniformly distributed inside a sphere
    u = np.random.rand()  # uniform [0, 1]
    r = amplitude * np.cbrt(u)  # r = amplitude * u^(1/3) for uniform in sphere
    theta = np.random.uniform(0, 2 * np.pi)  # azimuthal angle
    phi = np.arccos(2 * np.random.rand() - 1)  # polar angle (uniform on sphere)
    displacement = np.array([
        r * np.sin(phi) * np.cos(theta),
        r * np.sin(phi) * np.sin(theta),
        r * np.cos(phi),
    ])
    
    # Step 3: Apply the same perturbation to all points
    perturbed_cartesian = grid_points + displacement
    
    # Step 4: Wrap back into unit cell using periodic boundary conditions
    # Convert to fractional coordinates, apply mod 1, convert back to Cartesian
    frac_coords = lattice.get_fractional_coords(perturbed_cartesian)
    frac_coords = frac_coords % 1.0  # wrap into [0, 1)
    wrapped_cartesian = lattice.get_cartesian_coords(frac_coords)
    
    return wrapped_cartesian.tolist()
    
def get_evenly_points_on_line(structure: Structure, gap: float, walking_axis: int, line_loc_frac: list) -> list:
    other_axis_values = []
    other_axis = []
    if walking_axis == 0:
        other_axis_values = [line_loc_frac[1], line_loc_frac[2]]
        other_axis = [1, 2]
    elif walking_axis == 1:
        other_axis_values = [line_loc_frac[0], line_loc_frac[2]]
        other_axis = [0, 2]
    elif walking_axis == 2:
        other_axis_values = [line_loc_frac[0], line_loc_frac[1]]
        other_axis = [0, 1]
    else:
        raise ValueError("walking_axis should be 0, 1 or 2")

    lattice = structure.lattice.matrix
    length = structure.lattice.abc[walking_axis]

    # Calculate the number of points along the walking axis based on the gap
    num_points = int(length / gap)

    # Generate points along the walking axis in fractional coordinates
    points_along_axis = np.linspace(0, 1, num_points, endpoint=False)

    # Create the points in fractional coordinates
    fractional_coords = np.zeros((num_points, 3))
    fractional_coords[:, walking_axis] = points_along_axis
    fractional_coords[:, other_axis[0]] = other_axis_values[0]
    fractional_coords[:, other_axis[1]] = other_axis_values[1]

    # Convert fractional coordinates to Cartesian coordinates
    cartesian_coords = np.dot(fractional_coords, lattice)

    return cartesian_coords.tolist()

def find_neighbor_atoms(structure: Structure, points: list, radius: float, verbose=False) -> list:
    neighbors_coords_list = []
    neighbor_elements_list = []
    
    iterator = tqdm(points, desc="Finding neighbors") if verbose else points

    for point in iterator:
        # Find neighbors within the radius considering periodic boundary conditions
        neighbors = structure.get_sites_in_sphere(point, radius, include_index=True, include_image=True)
        # print(point, neighbors)
        
        neighbor_elements = [neighbor[0].specie.name for neighbor in neighbors]
        neighbor_coords = [neighbor[0].coords for neighbor in neighbors]
        neighbor_array = np.array(neighbor_coords)
        
        neighbors_coords_list.append(neighbor_array)
        neighbor_elements_list.append(neighbor_elements)
    
    return neighbors_coords_list, neighbor_elements_list

def make_element_list(structures, retrun_count=False):
    elements = set()
    for structure in tqdm(structures):
        for site in structure:
            elements.add(site.specie)
    sorted_elements = sorted(elements, key=lambda el: el.Z)
    if retrun_count:
        element_count_dict = {el: 0 for el in sorted_elements}
        for structure in structures:
            element_if_in_structure = {el: 0 for el in sorted_elements}
            for site in structure:
                element_if_in_structure[site.specie] = 1
            for el in sorted_elements:
                element_count_dict[el] += element_if_in_structure[el]
        return [el.symbol for el in sorted_elements], element_count_dict
    else:
        return [el.symbol for el in sorted_elements]

def get_element_onehot(element, element_list):
    onehot = np.zeros(len(element_list))
    onehot[element_list.index(element)] = 1
    return onehot

def get_element_onehot_pure_silica(element): # this do not reuqire a ordered structure
    return np.array([1, 0]) if element == 'Si' else np.array([0, 1])

def recover_element_from_onehot(onehot, element_list):
    return element_list[np.argmax(onehot)]

def minmax_target(targets):
    min_target = np.min(targets)
    max_target = np.max(targets)
    targets = np.array(targets)
    targets = (targets - min_target) / (max_target - min_target)
    print("min target", min_target)
    print("max target", max_target)
    return targets

def log_target(targets, scale_factor=1): #1000 for lza, 0.05 for coremof
    import math
    targets = np.array(targets) * scale_factor
    targets = np.array(targets) + 1
    targets = [math.log(x) for x in targets]
    return np.array(targets)

def zeolite_one_hot(atom_types):
    one_hot_list = []
    for atom_list in atom_types:
        one_hot = np.zeros((len(atom_list), 2))
        for ai, atom in enumerate(atom_list):
            if atom == 'Si':
                one_hot[ai, 0] = 1
            elif atom == 'O':
                one_hot[ai, 1] = 1
            else:
                raise ValueError(f"Unknown atom type: {atom}")
        one_hot_list.append(one_hot)
    return one_hot_list

def recover_from_one_hot_site(one_hot_list):
    atom_types = []
    for one_hot in one_hot_list:
        if one_hot.shape[0] != 2:
            raise ValueError(f"Invalid one-hot encoding: {one_hot}")
        if one_hot[0] == 1:
            atom_types.append('Si')
        elif one_hot[1] == 1:
            atom_types.append('O')
    return atom_types
    
    
def filter_non_ordered_structure(structures):
    preserve_idx = []
    for i, structure in enumerate(structures):
        if not structure.is_ordered:
            print("Non-ordered structure found")
            continue
        preserve_idx.append(i)
    structures = [structures[i] for i in preserve_idx]
    return structures, preserve_idx

def polt_3d_points(points):
    x_coords, y_coords, z_coords = zip(*points)

    # Create a 3D scatter plot
    fig = go.Figure(data=[go.Scatter3d(
        x=x_coords,
        y=y_coords,
        z=z_coords,
        mode='markers',
        marker=dict(
            size=4,
            color='blue',
            opacity=0.8
        )
    )])

    fig.update_layout(
        title='Evenly Spaced Points in the Unit Cell',
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z'
        )
    )
    return fig


def draw_structure_with_sphere(structure_file, sphere_center, sphere_radius):
    # Read the structure from file
    structure = read(structure_file)
    
    # Define atom type properties (add more as needed)
    atom_properties = {
        'O': {'radius': 0.1, 'color': 'red'},
        'Si': {'radius': 0.2, 'color': 'blue'},
        'N': {'radius': 0.1, 'color': 'purple'},
        'C': {'radius': 0.1, 'color': 'black'},
        'H': {'radius': 0.05, 'color': 'gray'},
        'Cd': {'radius': 0.15, 'color': 'orange'},
        'Cr': {'radius': 0.15, 'color': 'green'},
    }
    
    # Create a plot for both structure and sphere
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Calculate maximum distance for scaling transparency
    max_distance = max(np.linalg.norm(atom.position - sphere_center) for atom in structure)
    
    # Plot each atom with properties based on atom type and distance-based transparency
    for atom in structure:
        atom_type = atom.symbol
        pos = atom.position
        radius = atom_properties.get(atom_type, {}).get('radius', 0.5)  # Default radius
        color = atom_properties.get(atom_type, {}).get('color', 'gray')  # Default color
        
        # Calculate distance from sphere center
        distance = np.linalg.norm(pos - np.array(sphere_center))
        
        # Adjust alpha based on distance (closer atoms are more opaque)
        alpha = 0.9 - (distance / max_distance) * 0.5
        
        # Plot each atom as a sphere using scatter, with radius affecting size
        ax.scatter(pos[0], pos[1], pos[2], color=color, s=(radius * 100)**2, alpha=alpha, label=atom_type)
    
    # Generate the sphere as a 3D surface
    phi = np.linspace(0, np.pi, 30)
    theta = np.linspace(0, 2 * np.pi, 30)
    phi, theta = np.meshgrid(phi, theta)
    x = sphere_radius * np.sin(phi) * np.cos(theta) + sphere_center[0]
    y = sphere_radius * np.sin(phi) * np.sin(theta) + sphere_center[1]
    z = sphere_radius * np.cos(phi) + sphere_center[2]
    
    # Plot the sphere with a translucent color
    ax.plot_surface(x, y, z, color='cyan', alpha=0.3, edgecolor='none', label="Sphere")
    
    # Set axis limits based on the structure's cell dimensions
    cell = structure.get_cell()
    ax.set_xlim([0, cell[0, 0]])
    ax.set_ylim([0, cell[1, 1]])
    ax.set_zlim([0, cell[2, 2]])

    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title("Crystal Structure with Distance-Based Transparency")
    
    # Avoid duplicate labels in the legend by keeping only unique atom types
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys())
    
    plt.show()


def onehot_to_long(onehot): # onehot: (N, C)
    return torch.argmax(onehot, dim=1) # (N,)



def shrink_structure(structure):
    from pymatgen.core import Element

    new_structure = structure.copy()
    bond_cutoff = 1.3  # Approximate cutoff to detect H neighbors
    h_to_remove = set()

    for i, site in enumerate(new_structure):
        symbol = site.specie.symbol
        if symbol in ['C', 'N', 'O']:
            neighbors = new_structure.get_neighbors(site, bond_cutoff)
            h_neighbors = [n for n in neighbors if n.specie.symbol == 'H']
            h_count = len(h_neighbors)

            if symbol == 'C':
                if h_count == 1:
                    new_structure[i] = Element.from_Z(100)
                elif h_count == 2:
                    new_structure[i] = Element.from_Z(101)
                elif h_count == 3:
                    new_structure[i] = Element.from_Z(102)
            elif symbol == 'N':
                if h_count == 1:
                    new_structure[i] = Element.from_Z(103)
                elif h_count == 2:
                    new_structure[i] = Element.from_Z(104)
            elif symbol == 'O':
                if h_count == 1:
                    new_structure[i] = Element.from_Z(105)
                    
            for neighbor in h_neighbors:
                h_to_remove.add(neighbor.index)

    new_structure.remove_sites(sorted(h_to_remove, reverse=True))
    return new_structure


def make_graphs_from_sites(
    local_pos,
    atom_typs,
    radius,
    center=None,
    mode='h_exclude',
    bond_cutoff=2.4):

    bond_cutoff = bond_cutoff
    
    local_pos = np.array(local_pos)
    
    if center is not None:
        center = np.array(center)
        local_pos = local_pos - (center + radius)
    else:
        min_loc = np.min(local_pos, axis=0)
        local_pos = local_pos - min_loc
    
    inbox_silicon_loc = []
    for i, atom_typ in enumerate(atom_typs):
        if mode == 'silicon':
            if atom_typ == "Si":
                inbox_silicon_loc.append(local_pos[i])
        elif mode == 'h_exclude':
            if atom_typ != "H":
                inbox_silicon_loc.append(local_pos[i])
        
    if len(inbox_silicon_loc) == 0:
        return None
    inbox_silicon_loc = np.array(inbox_silicon_loc, dtype=float)
    
    pesudo_latt_len = radius * 2
    pesudo_latt = np.array([pesudo_latt_len, 0, 0, 0, pesudo_latt_len, 0, 0, 0, pesudo_latt_len]).reshape(3, 3)
    src_id, dst_id, images, bond_dist = find_points_in_spheres(
        inbox_silicon_loc,
        inbox_silicon_loc,
        r=bond_cutoff,
        pbc=np.array([0, 0, 0], dtype=int),
        lattice=pesudo_latt,
        tol=1.0e-6,
    )
    # remove self loop
    delete_id = []
    for i, si in enumerate(src_id):
        if si == dst_id[i]:
            delete_id.append(i)
    src_id = np.delete(src_id, delete_id)
    dst_id = np.delete(dst_id, delete_id)
    
    u, v = src_id.tolist(), dst_id.tolist()
    
    # Get unique nodes and re-index
    unique_nodes = sorted(set(u + v))
    node_mapping = {old_id: new_id for new_id, old_id in enumerate(unique_nodes)}
    u_reindexed = [node_mapping[node] for node in u]
    v_reindexed = [node_mapping[node] for node in v]

    # Build networkx graph
    g = nx.Graph()
    g.add_nodes_from(range(len(unique_nodes)))
    g.add_edges_from(zip(u_reindexed, v_reindexed))

    pesudo_latt = pesudo_latt + np.eye(3) * 1
    pesudo_structure = Structure(lattice=pesudo_latt, 
                                    species=atom_typs,
                                    coords=local_pos,
                                    coords_are_cartesian=True)
        
    return g, pesudo_structure

def plot_contribution_plotly(
    frame, 
    weights,
    crystal_parameters, 
    name=None, 
    projection='xy', 
    gridsize=(200,200), 
    real_space=False,
    title=None,
    sigma=1.0,
    clean=False,  # If True, remove all ticks/labels/titles
    save_name=None,  
    show_in_expand=None,  # [nx, ny] to expand the grid in two dimensions
    section=None,        # value in 0~1, if not None, plot section at this value
    thickness=0.1,       # thickness for section selection
    critical_value=None, # New parameter: set values below this to 0
    average=False,       # New parameter: if True, average weights in each bin
    colorscale='Blues',  # Colormap for the heatmap
    color_range=None,  # [min, max] for color scale (optional)
    vesta=True,  # Use VESTA-style lattice parameters
    strong_site_value=None,
):
    import scipy.ndimage
    assert projection in ['xy', 'xz', 'yz']
    if section is not None:
        assert 0 <= section <= 1, "section must be in [0, 1]"
    # expanded_cell = cellpar_to_cell(crystal_parameters)
    expanded_cell = Lattice.from_parameters(*crystal_parameters, vesta=vesta).matrix
    unit_cell = expanded_cell  # cell_expand_times is [1,1,1]
    all_positions = np.array(frame)
    weights = np.array(weights)
    inv_expanded = np.linalg.inv(expanded_cell)
    frac_expanded = all_positions @ inv_expanded
    frac_unit = frac_expanded % 1

    proj_dict = {'xy': (0, 1, 2), 'xz': (0, 2, 1), 'yz': (1, 2, 0)}
    i, j, k = proj_dict[projection]

    # Section filtering
    if section is not None:
        diff = np.abs(frac_unit[:, k] - section)
        mask = np.minimum(diff, 1 - diff) < (thickness / 2)
        frac_unit = frac_unit[mask]
        weights = weights[mask]
        if frac_unit.shape[0] == 0:
            print("No points found in the specified section and thickness.")
            return

    if real_space:
        real_positions = frac_unit @ unit_cell
        x = real_positions[:, i]
        y = real_positions[:, j]
        corners = np.array([
            [0, 0, 0],
            [1 if m == 0 else 0 for m in range(3)],
            [1 if m == 1 else 0 for m in range(3)],
            [1 if m == 2 else 0 for m in range(3)],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1]
        ])
        projected = corners @ unit_cell
        x_proj = projected[:, i]
        y_proj = projected[:, j]
        x_min, x_max = x_proj.min(), x_proj.max()
        y_min, y_max = y_proj.min(), y_proj.max()
        xlabel = f"{['x','y','z'][i]} (Å)"
        ylabel = f"{['x','y','z'][j]} (Å)"
    else:
        x = frac_unit[:, i]
        y = frac_unit[:, j]
        x_min, x_max = 0, 1
        y_min, y_max = 0, 1
        xlabel = f"{['x','y','z'][i]} (fractional)"
        ylabel = f"{['x','y','z'][j]} (fractional)"

    # Compute 2D weighted histogram
    if strong_site_value is not None:
        # Numerator: count of weights > strong_site_value in each bin
        mask_strong = weights > strong_site_value
        strong_counts, xedges, yedges = np.histogram2d(
            x[mask_strong], y[mask_strong],
            bins=gridsize,
            range=[[x_min, x_max], [y_min, y_max]],
            weights=None
        )
        # Denominator: total count in each bin
        total_counts, _, _ = np.histogram2d(
            x, y,
            bins=gridsize,
            range=[[x_min, x_max], [y_min, y_max]],
            weights=None
        )
        with np.errstate(invalid='ignore', divide='ignore'):
            counts = np.divide(strong_counts, total_counts)
            counts[np.isnan(counts)] = 0  # Set bins with no points to 0
    elif not average:
        counts, xedges, yedges = np.histogram2d(
            x, y,
            bins=gridsize,
            range=[[x_min, x_max], [y_min, y_max]],
            weights=weights
        )
    else:
        # Compute sum of weights and count of points per bin, then divide
        sum_weights, xedges, yedges = np.histogram2d(
            x, y,
            bins=gridsize,
            range=[[x_min, x_max], [y_min, y_max]],
            weights=weights
        )
        counts, _, _ = np.histogram2d(
            x, y,
            bins=gridsize,
            range=[[x_min, x_max], [y_min, y_max]],
            weights=None
        )
        with np.errstate(invalid='ignore', divide='ignore'):
            counts = np.divide(sum_weights, counts)
            counts[np.isnan(counts)] = 0  # Set bins with no points to 0

    # Smooth with Gaussian filter
    counts_smooth = scipy.ndimage.gaussian_filter(counts, sigma=sigma)

    # Apply critical value threshold
    if critical_value is not None:
        counts_smooth -= critical_value
        counts_smooth[counts_smooth < 0] = 0

    # Prepare grid for plotly
    x_centers = 0.5 * (xedges[:-1] + xedges[1:])
    y_centers = 0.5 * (yedges[:-1] + yedges[1:])

    # Expand the grid if show_in_expand is set
    if show_in_expand is not None and len(show_in_expand) == 2:
        nx, ny = show_in_expand
        counts_smooth = np.tile(counts_smooth, (nx, ny))
        x_period = x_max - x_min
        y_period = y_max - y_min
        x_centers = np.concatenate([x_centers + i * x_period for i in range(nx)])
        y_centers = np.concatenate([y_centers + j * y_period for j in range(ny)])
        x_min, x_max = x_centers[0], x_centers[-1]
        y_min, y_max = y_centers[0], y_centers[-1]

    contour_kwargs = dict(
        z=counts_smooth.T,
        x=x_centers,
        y=y_centers,
        colorscale=colorscale,
        colorbar=dict(title='Contribution') if not clean else None,
        contours_coloring='heatmap',
        showscale=not clean,
    )
    
    if color_range is not None:
        contour_kwargs['zmin'] = color_range[0]
        contour_kwargs['zmax'] = color_range[1]
            
    fig = go.Figure(       
        data=go.Contour(
            **contour_kwargs
        )
    )

    if not clean:
        section_str = f" section={section:.2f}" if section is not None else ""
        fig.update_layout(
            title=(f"{title or 'Contribution Projection'}"
                   + (f" ({name})" if name else "")
                   + f" ({projection.upper()}){section_str}"),
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            xaxis=dict(range=[x_min, x_max], scaleanchor="y", scaleratio=1),
            yaxis=dict(range=[y_min, y_max]),
            width=700, height=600,
        )
    else:
        fig.update_layout(
            xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, visible=False, range=[x_min, x_max]),
            yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, visible=False, range=[y_min, y_max]),
            margin=dict(l=0, r=0, t=0, b=0),
            width=700, height=600,
            coloraxis_showscale=False,
        )
        fig.update_traces(colorbar=None)

    if save_name is not None:
        fig.write_image(save_name)
    else:
        fig.show()

def plot_two_contribution_plotly(
    frame_1,
    weight_1,
    frame_2,
    weight_2,
    crystal_parameters,
    alphas=[0.5, 0.5],
    name=None,
    projection='xy',
    gridsize=(200, 200),
    real_space=False,
    title=None,
    sigma=1.0,
    clean=False,
    save_name=None,
    show_in_expand=None,
    section=None,
    thickness=0.1,
    critical_value=[None, None],  # List of two critical values
    average=False,
    color_range_1=None,
    color_range_2=None,
    colorscales=['Blues', 'Greens'],
    vesta=True,  # Use VESTA-style lattice parameters
):

    import scipy.ndimage

    assert projection in ['xy', 'xz', 'yz']
    assert len(alphas) == 2, "alphas must be a list of two values"
    assert isinstance(critical_value, (list, tuple)) and len(critical_value) == 2

    # expanded_cell = cellpar_to_cell(crystal_parameters)
    expanded_cell = Lattice.from_parameters(*crystal_parameters, vesta=vesta).matrix
    unit_cell = expanded_cell  # cell_expand_times is [1,1,1]
    proj_dict = {'xy': (0, 1, 2), 'xz': (0, 2, 1), 'yz': (1, 2, 0)}
    i, j, k = proj_dict[projection]

    contributions = []
    x_centers_list = []
    y_centers_list = []
    x_min, x_max, y_min, y_max = None, None, None, None

    for fi, (frame, weights) in enumerate([(frame_1, weight_1), (frame_2, weight_2)]):
        all_positions = np.array(frame)
        weights = np.array(weights)
        inv_expanded = np.linalg.inv(expanded_cell)
        frac_expanded = all_positions @ inv_expanded
        frac_unit = frac_expanded % 1

        # Section filtering
        if section is not None:
            diff = np.abs(frac_unit[:, k] - section)
            mask = np.minimum(diff, 1 - diff) < (thickness / 2)
            frac_unit = frac_unit[mask]
            weights = weights[mask]
            if frac_unit.shape[0] == 0:
                contributions.append(None)
                x_centers_list.append(None)
                y_centers_list.append(None)
                continue

        if real_space:
            real_positions = frac_unit @ unit_cell
            x = real_positions[:, i]
            y = real_positions[:, j]
            corners = np.array([
                [0, 0, 0],
                [1 if m == 0 else 0 for m in range(3)],
                [1 if m == 1 else 0 for m in range(3)],
                [1 if m == 2 else 0 for m in range(3)],
                [1, 1, 0],
                [1, 0, 1],
                [0, 1, 1],
                [1, 1, 1]
            ])
            projected = corners @ unit_cell
            x_proj = projected[:, i]
            y_proj = projected[:, j]
            x_min_f, x_max_f = x_proj.min(), x_proj.max()
            y_min_f, y_max_f = y_proj.min(), y_proj.max()
            xlabel = f"{['x','y','z'][i]} (Å)"
            ylabel = f"{['x','y','z'][j]} (Å)"
        else:
            x = frac_unit[:, i]
            y = frac_unit[:, j]
            x_min_f, x_max_f = 0, 1
            y_min_f, y_max_f = 0, 1
            xlabel = f"{['x','y','z'][i]} (fractional)"
            ylabel = f"{['x','y','z'][j]} (fractional)"

        if x_min is None:
            x_min, x_max = x_min_f, x_max_f
            y_min, y_max = y_min_f, y_max_f

        # Compute 2D weighted histogram
        if not average:
            counts, xedges, yedges = np.histogram2d(
                x, y,
                bins=gridsize,
                range=[[x_min, x_max], [y_min, y_max]],
                weights=weights
            )
        else:
            sum_weights, xedges, yedges = np.histogram2d(
                x, y,
                bins=gridsize,
                range=[[x_min, x_max], [y_min, y_max]],
                weights=weights
            )
            counts, _, _ = np.histogram2d(
                x, y,
                bins=gridsize,
                range=[[x_min, x_max], [y_min, y_max]],
                weights=None
            )
            with np.errstate(invalid='ignore', divide='ignore'):
                counts = np.divide(sum_weights, counts)
                counts[np.isnan(counts)] = 0  # Set bins with no points to 0

        # Smooth with Gaussian filter
        counts_smooth = scipy.ndimage.gaussian_filter(counts, sigma=sigma)

        # Apply critical value threshold
        if critical_value[fi] is not None:
            counts_smooth -= critical_value[fi]
            counts_smooth[counts_smooth < 0] = 0

        x_centers = 0.5 * (xedges[:-1] + xedges[1:])
        y_centers = 0.5 * (yedges[:-1] + yedges[1:])
        contributions.append(counts_smooth)
        x_centers_list.append(x_centers)
        y_centers_list.append(y_centers)

    # Expand the grid if show_in_expand is not None
    if show_in_expand is not None and len(show_in_expand) == 2:
        nx, ny = show_in_expand
        for idx in range(2):
            contributions[idx] = np.tile(contributions[idx], (nx, ny))
            x_period = x_max - x_min
            y_period = y_max - y_min
            x_centers_list[idx] = np.concatenate([x_centers_list[idx] + i * x_period for i in range(nx)])
            y_centers_list[idx] = np.concatenate([y_centers_list[idx] + j * y_period for j in range(ny)])
        x_min, x_max = x_centers_list[0][0], x_centers_list[0][-1]
        y_min, y_max = y_centers_list[0][0], y_centers_list[0][-1]

    # Plot both contributions
    fig = go.Figure()
    colormaps = colorscales
    color_ranges = [color_range_1, color_range_2]
    for idx in range(2):
        if contributions[idx] is None:
            continue
        contour_kwargs = dict(
            z=contributions[idx].T,
            x=x_centers_list[idx],
            y=y_centers_list[idx],
            colorscale=colormaps[idx],
            opacity=alphas[idx],
            colorbar=dict(title='Contribution') if (not clean and idx == 0) else None,
            contours_coloring='heatmap',
            showscale=(not clean and idx == 0),
            name=f"Frame {idx+1}"
        )
        if color_ranges[idx] is not None:
            contour_kwargs['zmin'] = color_ranges[idx][0]
            contour_kwargs['zmax'] = color_ranges[idx][1]
        fig.add_trace(go.Contour(**contour_kwargs))

    if not clean:
        section_str = f" section={section:.2f}" if section is not None else ""
        fig.update_layout(
            title=(f"{title or 'Two Frame Contribution Projection'}"
                   + (f" ({name})" if name else "")
                   + f" ({projection.upper()}){section_str}"),
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            xaxis=dict(range=[x_min, x_max], scaleanchor="y", scaleratio=1),
            yaxis=dict(range=[y_min, y_max]),
            width=700, height=600,
        )
    else:
        fig.update_layout(
            xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, visible=False, range=[x_min, x_max]),
            yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, visible=False, range=[y_min, y_max]),
            margin=dict(l=0, r=0, t=0, b=0),
            width=700, height=600,
            coloraxis_showscale=False,
        )
        fig.update_traces(colorbar=None)

    if save_name is not None:
        fig.write_image(save_name)
    else:
        fig.show()
    

def plot_adsorption_density(
    frames, 
    crystal_parameters, 
    cell_expand_times,
    name=None, 
    projection='xy', 
    gridsize=(200,200), 
    real_space=False,
    title=None,
    show_in_expand=None,  # [nx, ny] to expand the grid in two dimensions
    scatter=False,  # If True, plot points instead of hexbin
    scatter_size=2,  # Size of scatter points if scatter is True
    scatter_alpha=0.5,  # Alpha value for scatter points
    section=None,        # value in 0~1, if not None, plot section at this value
    thickness=0.1,       # thickness for section selection
    save_name=None,      # Optional: custom filename (PNG, SVG, etc.)
    clean=False,         # If True, remove all ticks/labels/titles
    vesta=True,
):
    if section is not None:
        assert 0 <= section <= 1, "section must be in [0, 1]"
    
    # expanded_cell = cellpar_to_cell(crystal_parameters)
    expanded_cell = Lattice.from_parameters(*crystal_parameters, vesta=vesta).matrix
    cell_expand_times = np.array(cell_expand_times)
    unit_cell = expanded_cell / cell_expand_times[:, None]
    all_positions = np.vstack([np.vstack(f) for f in frames])
    inv_expanded = np.linalg.inv(expanded_cell)
    frac_expanded = all_positions @ inv_expanded
    frac_unit = (frac_expanded * cell_expand_times) % 1

    proj_dict = {'xy': (0, 1, 2), 'xz': (0, 2, 1), 'yz': (1, 2, 0)}
    i, j, k = proj_dict[projection]

    # Section filtering
    if section is not None:
        diff = np.abs(frac_unit[:, k] - section)
        mask = np.minimum(diff, 1 - diff) < (thickness / 2)
        frac_unit = frac_unit[mask]
        if frac_unit.shape[0] == 0:
            print("No points found in the specified section and thickness.")
            return
        
    if real_space:
        real_positions = frac_unit @ unit_cell
        x = real_positions[:, i]
        y = real_positions[:, j]
        corners = np.array([
            [0, 0, 0],
            [1 if k == 0 else 0 for k in range(3)],
            [1 if k == 1 else 0 for k in range(3)],
            [1 if k == 2 else 0 for k in range(3)],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1]
        ])
        projected = corners @ unit_cell
        x_proj = projected[:, i]
        y_proj = projected[:, j]
        x_min, x_max = x_proj.min(), x_proj.max()
        y_min, y_max = y_proj.min(), y_proj.max()
        xlabel = f"{['x','y','z'][i]} (Å)"
        ylabel = f"{['x','y','z'][j]} (Å)"
    else:
        x = frac_unit[:, i]
        y = frac_unit[:, j]
        x_min, x_max = 0, 1
        y_min, y_max = 0, 1
        xlabel = f"{['x','y','z'][i]} (fractional)"
        ylabel = f"{['x','y','z'][j]} (fractional)"

    # Expand the grid if show_in_expand is set
    if show_in_expand is not None and len(show_in_expand) == 2:
        nx, ny = show_in_expand
        x_period = x_max - x_min
        y_period = y_max - y_min
        x_list = []
        y_list = []
        for ix in range(nx):
            for iy in range(ny):
                x_list.append(x + ix * x_period)
                y_list.append(y + iy * y_period)
        x = np.concatenate(x_list)
        y = np.concatenate(y_list)
        x_min, x_max = x_min, x_min + nx * x_period
        y_min, y_max = y_min, y_min + ny * y_period
    
    plt.figure(figsize=(8, 6))
    if scatter:
        plt.scatter(
            x, y,
            s=scatter_size,
            alpha=scatter_alpha,
            color='blue',
            edgecolor='none'
        )
    else:
        hb = plt.hexbin(
            x, y,
            gridsize=gridsize if isinstance(gridsize, int) else gridsize,
            extent=(x_min, x_max, y_min, y_max),
            mincnt=1,
            linewidths=0,
            cmap='Blues'
        )   
        if not clean:
            plt.colorbar(hb, label='Density')
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    if not clean:
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        if title is None:
            title = 'Adsorption Density Projection'
        if name:
            plt.title(f'{title} ({name})  ({projection.upper()})')
        else:
            plt.title(f'{title} ({projection.upper()})')
    else:
        plt.xticks([])
        plt.yticks([])
        plt.xlabel("")
        plt.ylabel("")
        plt.title("")
        plt.gca().set_xticklabels([])
        plt.gca().set_yticklabels([])
    plt.gca().set_aspect('equal')
    if save_name is not None:
        plt.savefig(save_name, bbox_inches='tight', dpi=300)
        plt.close()
    else:
        plt.show()


def plot_adsorption_density_plotly(
    frames, 
    crystal_parameters, 
    cell_expand_times,
    name=None, 
    projection='xy', 
    gridsize=(200,200), 
    real_space=False,
    title=None,
    sigma=1.0,
    clean=False,  # If True, remove all ticks/labels/titles
    save_name=None,  # Optional: custom filename (HTML)
    show_in_expand=None,  # [nx, ny] to expand the grid in two dimensions
    section=None,        # value in 0~1, if not None, plot section at this value
    thickness=0.1,       # thickness for section selection (fractional)
    color_range=None,    # [min, max] for color scale
    draw_counts=True,  #if False, plot density instead of counts
    atom_in_molecule=1, # number of atoms in a molecule, used to calculate molecular density (default 1, for single atom systems like N2 , etc.)
    colorscale = 'Blues',  # Colormap for the contour plot
    vesta=True,  # Use VESTA-style lattice parameters
):
    assert projection in ['xy', 'xz', 'yz']
    if section is not None:
        assert 0 <= section <= 1, "section must be in [0, 1]"
    # expanded_cell = cellpar_to_cell(crystal_parameters)
    expanded_cell = Lattice.from_parameters(*crystal_parameters, vesta=vesta).matrix
    cell_expand_times = np.array(cell_expand_times)
    unit_cell = expanded_cell / cell_expand_times[:, None]
    all_positions = np.vstack([np.vstack(f) for f in frames])
    inv_expanded = np.linalg.inv(expanded_cell)
    frac_expanded = all_positions @ inv_expanded
    frac_unit = (frac_expanded * cell_expand_times) % 1

    proj_dict = {'xy': (0, 1, 2), 'xz': (0, 2, 1), 'yz': (1, 2, 0)}
    i, j, k = proj_dict[projection]

    # Section filtering
    if section is not None:
        diff = np.abs(frac_unit[:, k] - section)
        mask = np.minimum(diff, 1 - diff) < (thickness / 2)
        frac_unit = frac_unit[mask]
        if frac_unit.shape[0] == 0:
            print("No points found in the specified section and thickness.")
            return

    if real_space:
        real_positions = frac_unit @ unit_cell
        x = real_positions[:, i]
        y = real_positions[:, j]
        corners = np.array([
            [0, 0, 0],
            [1 if m == 0 else 0 for m in range(3)],
            [1 if m == 1 else 0 for m in range(3)],
            [1 if m == 2 else 0 for m in range(3)],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1]
        ])
        projected = corners @ unit_cell
        x_proj = projected[:, i]
        y_proj = projected[:, j]
        x_min, x_max = x_proj.min(), x_proj.max()
        y_min, y_max = y_proj.min(), y_proj.max()
        xlabel = f"{['x','y','z'][i]} (Å)"
        ylabel = f"{['x','y','z'][j]} (Å)"
    else:
        x = frac_unit[:, i]
        y = frac_unit[:, j]
        x_min, x_max = 0, 1
        y_min, y_max = 0, 1
        xlabel = f"{['x','y','z'][i]} (fractional)"
        ylabel = f"{['x','y','z'][j]} (fractional)"

    # Compute 2D histogram
    counts, xedges, yedges = np.histogram2d(
        x, y,
        bins=gridsize,
        range=[[x_min, x_max], [y_min, y_max]]
    )
    # Smooth with Gaussian filter
    counts_smooth = scipy.ndimage.gaussian_filter(counts, sigma=sigma)

    if not draw_counts:
        # Calculate grid cell area (projected 2D volume)
        if real_space:
            grid_area = ((x_max - x_min) / gridsize[0]) * ((y_max - y_min) / gridsize[1])
        else:
            # Fractional area, scale by unit cell area in projected plane
            vec1 = unit_cell[i]
            vec2 = unit_cell[j]
            cell_area = np.linalg.norm(np.cross(vec1, vec2))
            grid_area = cell_area / (gridsize[0] * gridsize[1])
        n_frames = len(frames)

        # Calculate thickness in angstroms for the selected axis
        # The thickness is the fractional thickness times the real cell length along the k-th axis
        real_thickness = np.linalg.norm(unit_cell[k]) * thickness if section is not None else None
        
        if section is not None:
            grid_volume = grid_area * real_thickness
        else:
            grid_volume = grid_area * np.linalg.norm(unit_cell[k])  # Full cell height if no section

        counts_smooth = counts_smooth / (grid_volume * n_frames * atom_in_molecule)
        colorbar_label = 'Density'
    else:
        colorbar_label = 'Counts'

    # Prepare grid for plotly
    x_centers = 0.5 * (xedges[:-1] + xedges[1:])
    y_centers = 0.5 * (yedges[:-1] + yedges[1:])

    # Expand the grid if show_in_expand is set
    if show_in_expand is not None and len(show_in_expand) == 2:
        nx, ny = show_in_expand
        counts_smooth = np.tile(counts_smooth, (nx, ny))
        x_period = x_max - x_min
        y_period = y_max - y_min
        x_centers = np.concatenate([x_centers + i * x_period for i in range(nx)])
        y_centers = np.concatenate([y_centers + j * y_period for j in range(ny)])
        x_min, x_max = x_centers[0], x_centers[-1]
        y_min, y_max = y_centers[0], y_centers[-1]

    contour_kwargs = dict(
        z=counts_smooth.T,
        x=x_centers,
        y=y_centers,
        colorscale=colorscale,
        colorbar=dict(title=colorbar_label) if not clean else None,
        contours_coloring='heatmap',
        showscale=not clean,
    )
    if color_range is not None:
        contour_kwargs['zmin'] = color_range[0]
        contour_kwargs['zmax'] = color_range[1]

    fig = go.Figure(
        data=go.Contour(**contour_kwargs)
    )

    if not clean:
        section_str = f" section={section:.2f}" if section is not None else ""
        fig.update_layout(
            title=(f"{title or 'Adsorption Density Projection'}"
                   + (f" ({name})" if name else "")
                   + f" ({projection.upper()}){section_str}"),
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            xaxis=dict(range=[x_min, x_max], scaleanchor="y", scaleratio=1),
            yaxis=dict(range=[y_min, y_max]),
            width=700, height=600,
        )
    else:
        fig.update_layout(
            xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, visible=False, range=[x_min, x_max]),
            yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, visible=False, range=[y_min, y_max]),
            margin=dict(l=0, r=0, t=0, b=0),
            width=700, height=600,
            coloraxis_showscale=False,
        )
        fig.update_traces(colorbar=None)

    if save_name is not None:
        fig.write_image(save_name)
    else:
        fig.show()


def plot_two_frame_density_plotly(
    frames_1, 
    frames_2,
    crystal_parameters, 
    cell_expand_times,
    alphas=[0.5, 0.5],
    name=None, 
    projection='xy', 
    gridsize=(200,200), 
    real_space=False,
    title=None,
    sigma=1.0,
    clean=False,  # If True, remove all ticks/labels/titles
    save_name=None,  # Optional: custom filename (HTML)
    show_in_expand=None,  # [nx, ny] to expand the grid in two dimensions
    section=None,        # value in 0~1, if not None, plot section at this value
    thickness=0.1,       # thickness for section selection
    color_range_1=None,  # [min, max] for color scale of first frame
    color_range_2=None,  # [min, max] for color scale of second frame
    draw_counts=True,    # if False, plot density instead of counts
    atom_in_molecule=[1, 1],
    colorscales=['Blues', 'Greens'],
    seletivity=False,  
    seletivity_critical=None,
    vesta=True,  # Use VESTA-style lattice parameters
    ignore_zero_frame2=True,
    seletivity_upper_limit=None,  # If set, limit the selectivity to this value
):

    import scipy.ndimage

    assert projection in ['xy', 'xz', 'yz']
    assert len(alphas) == 2, "alphas must be a list of two values"

    # expanded_cell = cellpar_to_cell(crystal_parameters)
    expanded_cell = Lattice.from_parameters(*crystal_parameters, vesta=vesta).matrix
    cell_expand_times = np.array(cell_expand_times)
    unit_cell = expanded_cell / cell_expand_times[:, None]
    proj_dict = {'xy': (0, 1, 2), 'xz': (0, 2, 1), 'yz': (1, 2, 0)}
    i, j, k = proj_dict[projection]

    densities = []
    x_centers_list = []
    y_centers_list = []
    x_min, x_max, y_min, y_max = None, None, None, None
    
    for fi, frame_set in enumerate([frames_1, frames_2]):
        all_positions = np.vstack([np.vstack(f) for f in frame_set])
        inv_expanded = np.linalg.inv(expanded_cell)
        frac_expanded = all_positions @ inv_expanded
        frac_unit = (frac_expanded * cell_expand_times) % 1

        # Section filtering
        if section is not None:
            diff = np.abs(frac_unit[:, k] - section)
            mask = np.minimum(diff, 1 - diff) < (thickness / 2)
            frac_unit = frac_unit[mask]
            if frac_unit.shape[0] == 0:
                densities.append(None)
                x_centers_list.append(None)
                y_centers_list.append(None)
                continue

        if real_space:
            real_positions = frac_unit @ unit_cell
            x = real_positions[:, i]
            y = real_positions[:, j]
            corners = np.array([
                [0, 0, 0],
                [1 if m == 0 else 0 for m in range(3)],
                [1 if m == 1 else 0 for m in range(3)],
                [1 if m == 2 else 0 for m in range(3)],
                [1, 1, 0],
                [1, 0, 1],
                [0, 1, 1],
                [1, 1, 1]
            ])
            projected = corners @ unit_cell
            x_proj = projected[:, i]
            y_proj = projected[:, j]
            x_min_f, x_max_f = x_proj.min(), x_proj.max()
            y_min_f, y_max_f = y_proj.min(), y_proj.max()
            xlabel = f"{['x','y','z'][i]} (Å)"
            ylabel = f"{['x','y','z'][j]} (Å)"
        else:
            x = frac_unit[:, i]
            y = frac_unit[:, j]
            x_min_f, x_max_f = 0, 1
            y_min_f, y_max_f = 0, 1
            xlabel = f"{['x','y','z'][i]} (fractional)"
            ylabel = f"{['x','y','z'][j]} (fractional)"

        if x_min is None:
            x_min, x_max = x_min_f, x_max_f
            y_min, y_max = y_min_f, y_max_f

        # Compute 2D histogram
        counts, xedges, yedges = np.histogram2d(
            x, y,
            bins=gridsize,
            range=[[x_min, x_max], [y_min, y_max]]
        )
        # Smooth with Gaussian filter
        counts_smooth = scipy.ndimage.gaussian_filter(counts, sigma=sigma)

        # If draw_counts is False, convert to density
        if not draw_counts:
            if real_space:
                grid_area = ((x_max - x_min) / gridsize[0]) * ((y_max - y_min) / gridsize[1])
            else:
                vec1 = unit_cell[i]
                vec2 = unit_cell[j]
                cell_area = np.linalg.norm(np.cross(vec1, vec2))
                grid_area = cell_area / (gridsize[0] * gridsize[1])
            n_frames = len(frame_set)

            # Calculate thickness in angstroms for the selected axis
            real_thickness = np.linalg.norm(unit_cell[k]) * thickness if section is not None else None

            if section is not None:
                grid_volume = grid_area * real_thickness
            else:
                grid_volume = grid_area * np.linalg.norm(unit_cell[k])

            counts_smooth = counts_smooth / (grid_volume * n_frames * atom_in_molecule[fi])
        densities.append(counts_smooth)
        x_centers = 0.5 * (xedges[:-1] + xedges[1:])
        y_centers = 0.5 * (yedges[:-1] + yedges[1:])
        x_centers_list.append(x_centers)
        y_centers_list.append(y_centers)

    # Expand the grid if show_in_expand is not None
    if show_in_expand is not None and len(show_in_expand) == 2:
        nx, ny = show_in_expand
        for idx in range(2):
            densities[idx] = np.tile(densities[idx], (nx, ny))
            x_period = x_max - x_min
            y_period = y_max - y_min
            x_centers_list[idx] = np.concatenate([x_centers_list[idx] + i * x_period for i in range(nx)])
            y_centers_list[idx] = np.concatenate([y_centers_list[idx] + j * y_period for j in range(ny)])
        x_min, x_max = x_centers_list[0][0], x_centers_list[0][-1]
        y_min, y_max = y_centers_list[0][0], y_centers_list[0][-1]

    fig = go.Figure()
    colormaps = colorscales
    color_ranges = [color_range_1, color_range_2]

    if seletivity:
        arr1 = densities[0]
        arr2 = densities[1]
        
        selectivity_grid = np.zeros_like(arr1)
        
        if ignore_zero_frame2:
            mask = (arr2 > 0)
            selectivity_grid[mask] = arr1[mask] / (arr2[mask] + 1e-12)
            selectivity_grid[~mask] = 0
        else:
            selectivity_grid = arr1 / (arr2 + 1e-12)
            
        if seletivity_upper_limit is not None:
            selectivity_grid = np.clip(selectivity_grid, 0, seletivity_upper_limit)
            
        if seletivity_critical is not None:
            mask_2 = arr1 < seletivity_critical
            selectivity_grid[mask_2] = 0

        contour_kwargs = dict(
            z=selectivity_grid.T,
            x=x_centers_list[0],
            y=y_centers_list[0],
            colorscale=colormaps[0],
            opacity=alphas[0],
            colorbar=dict(title='Selectivity') if not clean else None,
            contours_coloring='heatmap',
            showscale=not clean,
            name="Selectivity"
        )
        
        if color_ranges[0] is not None:
            contour_kwargs['zmin'] = color_ranges[0][0]
            contour_kwargs['zmax'] = color_ranges[0][1]
            
        fig.add_trace(go.Contour(**contour_kwargs))
    else:
        for idx in range(2):
            if densities[idx] is None:
                continue
            contour_kwargs = dict(
                z=densities[idx].T,
                x=x_centers_list[idx],
                y=y_centers_list[idx],
                colorscale=colormaps[idx],
                opacity=alphas[idx],
                colorbar=dict(title='Density') if (not clean and idx == 0) else None,
                contours_coloring='heatmap',
                showscale=(not clean and idx == 0),
                name=f"Frame {idx+1}"
            )
            if color_ranges[idx] is not None:
                contour_kwargs['zmin'] = color_ranges[idx][0]
                contour_kwargs['zmax'] = color_ranges[idx][1]
            fig.add_trace(go.Contour(**contour_kwargs))

    if not clean:
        section_str = f" section={section:.2f}" if section is not None else ""
        fig.update_layout(
            title=(f"{title or ('Selectivity' if seletivity else 'Two Frame Density Projection')}"
                   + (f" ({name})" if name else "")
                   + f" ({projection.upper()}){section_str}"),
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            xaxis=dict(range=[x_min, x_max], scaleanchor="y", scaleratio=1),
            yaxis=dict(range=[y_min, y_max]),
            width=700, height=600,
        )
    else:
        fig.update_layout(
            xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, visible=False, range=[x_min, x_max]),
            yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, visible=False, range=[y_min, y_max]),
            margin=dict(l=0, r=0, t=0, b=0),
            width=700, height=600,
            coloraxis_showscale=False,
        )
        fig.update_traces(colorbar=None)

    if save_name is not None:
        fig.write_image(save_name)
    else:
        fig.show()
