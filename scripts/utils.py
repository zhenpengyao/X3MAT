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
