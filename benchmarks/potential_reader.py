import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.neighbors import KDTree, KNeighborsRegressor
import os
import pandas as pd
from tqdm import tqdm
import multiprocessing as mp

def generate_perpendicular_vectors(v1):
    # Generate a random vector v2 with the same dimension as v1
    v2 = np.random.rand(*v1.shape)

    # Calculate the dot product between v1 and v2
    dot_product = np.dot(v1, v2)

    # Subtract the projection of v2 onto v1 from v2
    v2 -= dot_product * v1

    # Normalize v2 to have unit length
    v2 /= np.linalg.norm(v2)

    # Calculate the cross product between v1 and v2 to obtain v3
    v3 = np.linalg.norm(np.cross(v1, v2))

    return v2, v3

def generate_perpendicular_vector(v1):
    # Generate a random vector v2 with the same dimension as v1
    v2 = np.random.rand(*v1.shape)

    # Calculate the dot product between v1 and v2
    dot_product = np.dot(v1, v2)

    # Subtract the projection of v2 onto v1 from v2
    v2 -= dot_product * v1

    # Normalize v2 to have unit length
    v2 /= np.linalg.norm(v2)

    return v2

def get_spherical_potential(potential, center, rcut, numbers=10):
    '''
    sample the potential from r=0 to r=rcut, for 'numbers' times
    each sample is taken from a surface of a sphere with radius r and height dr=rcut/numbers
    potential should be a 2d array, and potential[xi, yi, zi] will give [x, y, z, potential]
    '''
    center = np.array([center])
    dr = float(rcut) / numbers
    r_list = np.linspace(0.0, rcut, numbers)
    spherical_potential = []
    
    kdtree = KDTree(potential[:, :3])

    former_indices = np.array([])

    for r in r_list:

        indices, _ = kdtree.query_radius(center, r + dr, count_only=False, return_distance=True, sort_results=True)
        # print(indices)
        indices = indices[0].astype(int)

        current_indices = indices[len(former_indices):]
        current_pot = potential[current_indices, 3]
        current_pot = current_pot[~np.isnan(current_pot)]
        current_pot = current_pot[~np.isinf(current_pot)]
        spherical_potential.append(np.average(current_pot))
        if spherical_potential[-1] < 0:
            spherical_potential[-1] = 0.0
        former_indices = indices
    

    return np.log(np.array(spherical_potential)+1) # TODO: make the log optional

def get_spherical_potential_bruce_force(potential, center, rcut, numbers=10):

    center = np.array([center])
    dr = float(rcut) / numbers
    r_list = np.linspace(0.0, rcut, numbers)
    spherical_potential = []

    xmin = np.min(potential[:, 0])
    xmax = np.max(potential[:, 0])
    ymin = np.min(potential[:, 1])
    ymax = np.max(potential[:, 1])
    zmin = np.min(potential[:, 2])
    zmax = np.max(potential[:, 2])

    xL = xmax - xmin
    yL = ymax - ymin
    zL = zmax - zmin
    # since the structure is periodic, expand the potential 
    potential_expanded = []
    for xshift in [-xL, 0, xL]:
        for yshift in [-yL, 0, yL]:
            for zshift in [-zL, 0, zL]:
                potential_shifted = potential.copy()
                potential_shifted[:, :3] += np.array([xshift, yshift, zshift])
                potential_expanded.append(potential_shifted)
    potential = np.vstack(potential_expanded)

    former_indices = np.array([])

    for r in r_list:
        indices = np.where(np.linalg.norm(potential[:, :3] - center, axis=1) < r + dr)[0]
        current_indices = [i for i in indices if i not in former_indices]
        current_pot = potential[current_indices, 3]
        current_pot = current_pot[~np.isnan(current_pot)]
        current_pot = current_pot[~np.isinf(current_pot)]
        assert len(current_pot) > 0, "no potential found in the sphere ring"
        spherical_potential.append(np.average(current_pot))
        if spherical_potential[-1] < 0:
            spherical_potential[-1] = 0.0
        former_indices = indices

    return np.log(np.array(spherical_potential)+1) # TODO: make the log optional

def _process_potential_block(potential_block, centers, rcut, numbers):
    dr = float(rcut) / numbers
    r_list = np.linspace(0.0, rcut, numbers)
    pockets_block = np.zeros((len(centers), numbers))
    counts_block = np.zeros((len(centers), numbers))
    for i in range(potential_block.shape[0]):
        pot_curr = potential_block[i, 3]
        for j in range(len(centers)):
            center = centers[j]
            r = np.linalg.norm(potential_block[i, :3] - center)
            for ri, r_limit in enumerate(r_list):
                if r < r_limit + dr:
                    pockets_block[j, ri] += pot_curr
                    counts_block[j, ri] += 1
                    break
    return (pockets_block, counts_block)

def process_potential_block(args):
    return _process_potential_block(*args)

def get_spherical_potential_bruce_force2(potential, centers, rcut, numbers):

    xmin = np.min(potential[:, 0])
    xmax = np.max(potential[:, 0])
    ymin = np.min(potential[:, 1])
    ymax = np.max(potential[:, 1])
    zmin = np.min(potential[:, 2])
    zmax = np.max(potential[:, 2])

    xL = xmax - xmin
    yL = ymax - ymin
    zL = zmax - zmin

    potential_expanded = []
    for xshift in [-xL, 0, xL]:
        for yshift in [-yL, 0, yL]:
            for zshift in [-zL, 0, zL]:
                potential_shifted = potential.copy()
                potential_shifted[:, :3] += np.array([xshift, yshift, zshift])
                potential_expanded.append(potential_shifted)
    
    # process each potential part in parallel
    pockets = np.zeros((len(centers), numbers))
    counts = np.zeros((len(centers), numbers))
    
    args_list = []
    for block_id in range(len(potential_expanded)):
        args_list.append((potential_expanded[block_id], np.copy(centers), rcut, numbers))
        
    with mp.Pool(mp.cpu_count()) as pool:
        result_blocks = pool.map(process_potential_block, args_list)
        
    for pockets_block, count_block in result_blocks:
        pockets += pockets_block
        counts += count_block
    
    # average the pockets by counts
    assert np.all(counts > 0), "no potential found in the sphere ring, the empty fraction is "+ str(np.sum(counts==0)/counts.size)
    pockets = pockets / counts
    
    return np.log(np.array(pockets)+1.0) # TODO: make the log optional
    
            

def get_vector_potential(potential, center, direction, length, numbers, cylinder_r, sample_numbers=100):
    center = np.array([center])
    direction = np.array(direction)
    dr = float(length) / numbers
    r_list = np.linspace(0.0, length, numbers)
    spherical_potential = []

    # vx, vy = generate_perpendicular_vectors(direction)
    # assert np.dot(vx, direction) < 1e-8
    # assert np.linalg.norm(vx) - 1.0 < 1e-8

    # Create KDTree from center array
    knn = KNeighborsRegressor(n_neighbors=2)
    knn.fit(potential[:, :3], potential[:, 3])

    for r in r_list:
        res = []
        for i in range(sample_numbers):
            
            p = center[0] + generate_perpendicular_vector(direction)
            
            p = p + direction * (r + random.random() * dr)

            pred = knn.predict(np.array([p]))[0]

            if pred < 0:
                pred = 0.0

            res.append(pred)

        res = np.array(res)
        
        res = res[~np.isnan(res)]
        res = res[~np.isinf(res)]

        spherical_potential.append(
            np.average(
                np.log(res+1)
                )
            )
    
    return np.array(spherical_potential)


def get_vector_potential2(
        potential, 
        center, 
        direction, 
        length, 
        numbers, 
        cylinder_r, 
        sample_numbers=100,
        sample_radius=0.2):
    center = np.array([center])
    direction = np.array(direction)
    dr = float(length) / numbers
    r_list = np.linspace(0.0, length, numbers)
    direction_potential = []

    vx, _ = generate_perpendicular_vectors(direction)

    kdtree = KDTree(potential[:, :3])
    
    for r in r_list:
        res = []
        for i in range(sample_numbers):
            selected_cr = random.random() * cylinder_r
            theta = random.random() * 2 * np.pi
            p = center[0] + vx * selected_cr * np.cos(theta)
            p = p + direction * (r + random.random() * dr)
            # print(p)
            # print(np.array([p]))
            indices, _ = kdtree.query_radius(
                np.array([p]),
                sample_radius, count_only=False, return_distance=True, sort_results=True)

            indices = indices[0].astype(int)
            
            # abondon all nan values
            indices = indices[~np.isnan(potential[indices, 3])]

            res.append(
                np.average(potential[indices, 3])
                )

        res = np.array(res)
        direction_potential.append(
            np.average(
                np.log(res+1)
                )
            )
    
    return np.array(direction_potential)


def load_potential(potential_file_path):
    '''
    read the potential from potential_file_path
    each line is like x\t y\t z\t potential\t partial_potential\t\n
    '''
    potentials = []
    
    with open(potential_file_path, "r") as file:
        for line in file:
            # Split the line into x, y, z, potential, and partial_potential values
            x, y, z, potential, partial_potential = line.strip().split("\t")
            
            # Convert the values to the appropriate data types
            x = float(x)
            y = float(y)
            z = float(z)
            potential = float(potential)
            partial_potential = float(partial_potential)

            potentials.append([x, y, z, potential, partial_potential])
    
    return np.array(potentials)

def load_potential_fast(potential_file_path):
    '''
    read the potential from potential_file_path
    each line is like x\t y\t z\t potential\t partial_potential\t\n
    '''
    # Define the column names
    column_names = ['x', 'y', 'z', 'potential', 'partial_potential']

    # Load the data
    potentials = pd.read_csv(potential_file_path, sep='\t', header=None, names=column_names, dtype=float)


    return potentials.values

def get_spherical_potential_sequence(potential, center, rcut, numbers=10):
    '''
    this is a faster altenative to get_spherical_potential
    only works when the x, y, z in potentials stored in a sorted order
    x, y, z increases from 0, 0, 0 to the maximum value
    index 0 of the potential array is 0,0,0
    index 1 of the potential array is dx,0,0 ... etc
    '''

    # 1. search the grid size of the potential array
    # that is, the max index when y first changes from 0 to dy

    ymin = potential[0][1]
    xmin = potential[0][0]
    zmin = potential[0][2]
    xmax = potential[-1][0]
    ymax = potential[-1][1]
    zmax = potential[-1][2]
    dx = potential[1][0] - potential[0][0]
    grid_size_x = round((xmax - xmin) / dx) + 1
    # print(dx, (xmax - xmin) / dx, round((xmax - xmin) / dx))
    # print(grid_size_x, potential.shape[0])
    dy = potential[grid_size_x][1] - potential[0][1]
    grid_size_y = round((ymax - ymin) / dy) + 1
    dz = potential[grid_size_y*grid_size_x][2] - potential[0][2]
    grid_size_z = round((zmax - zmin) / dz) + 1
    grid_size = [grid_size_z, grid_size_y , grid_size_x]
    new_potential = np.reshape(potential, grid_size + [5])    
    
    # print(new_potential[0,0,0])
    # print(new_potential[0,0,1])
    # print(new_potential[0,1,0])
    # print(new_potential[1,0,0])

    # 2. only consider the potential inside the cube (center-r, center+r)
    min_indexs = [(center[0] - rcut) / dx, (center[1] - rcut) / dy, (center[2] - rcut)/ dz]
    max_indexs = [(center[0] + rcut) / dx, (center[1] + rcut) / dy, (center[2] + rcut)/ dz]
    for i in range(3):
        min_indexs[i] = int(min_indexs[i])
        max_indexs[i] = int(max_indexs[i])
        if min_indexs[i] < 0:
            min_indexs[i] = 0
        if max_indexs[i] > grid_size[2-i]:
            max_indexs[i] = grid_size[2-i]

    sub_potential = new_potential[
            min_indexs[2]:max_indexs[2], 
            min_indexs[1]:max_indexs[1], 
            min_indexs[0]:max_indexs[0],
            :
        ]
    # print(sub_potential.shape)

    # 3. find the index of the potential array that is inside the sphere with radius r and origin center
    # Noted that the sphere is inside the cube
    sub_potential = np.reshape(sub_potential, (-1, 5))

    # # remove the points that potential = 0.0 in sub_potential
    # sub_potential = sub_potential[abs(sub_potential[:, 3])>1e-2]

    # print(sub_potential[0,:])
    # print(sub_potential[1,:])
    # print(sub_potential[2,:])

    kd = KDTree(sub_potential[:, :3])
    
    spherical_potential = []
    former_indices = np.array([])
    r_list = np.linspace(0.0, rcut, numbers)
    dr = float(rcut) / numbers
    for r in r_list:
        indices, _ = kd.query_radius([center], r+dr, count_only=False, return_distance=True, sort_results=True)
        indices = indices[0].astype(int)

        current_indices = indices[len(former_indices):]
        spherical_potential.append(np.average(sub_potential[current_indices, 3]))
        former_indices = indices
    

    return np.log(np.array(spherical_potential)+1) # TODO: make the log optional


def test_potential():

    potential_file = "./zeolites_potentials/SFO-0.txt"
    cif_file = "./zeolite_cif/SFO-0.cif"
    from pymatgen.core import Structure, Element

    # s = Structure.from_file(cif_file) 
    # s.to("YUG-0.cif", fmt="cif")
    # coords = []
    # for i, site in enumerate(s):
    #     if site.species_string == "Si":
    #         coords.append(site.coords)

    # also try to load by ASE
    from ase.io import read
    ase_s = read(cif_file, format="cif")
    _coords = ase_s.get_positions()
    coords = []
    elements = ase_s.get_chemical_symbols()
    for i in range(_coords.shape[0]):
        if elements[i] == "Si":
            coords.append(_coords[i])


    potentials = load_potential(potential_file)
    coords = np.array(coords)

    # p = [8.14887809,  5.3001072,  -3.07218912]
    # result = get_spherical_potential(potentials, p, rcut=2.0,numbers=15)
    # print(result)
    for i in range(coords.shape[0]):
        point = coords[i,:]
        result = get_spherical_potential(potentials, point, rcut=2.0,numbers=15)
        print(point)
        print(result)

    # speed test
    # import time
    # start = time.time()
    # for _ in range(1):
    #     result = get_spherical_potential(potentials, [3.2514, 3.6717, 1.1158], rcut=2.0,numbers=15)
    # end = time.time()
    # print(end - start)
    # print(result)
    # start = time.time()
    # for _ in range(1):
    #     result = get_spherical_potential_sequence(potentials, [3.2514, 3.6717, 1.1158], rcut=2.0,numbers=15)
    # end = time.time()
    # print(end - start)
    # print(result)
    # result = get_spherical_potential_sequence(potentials, [2.0,2.5,0.0], rcut=2.0,numbers=15)
    # print(result)
    
    visualize_potential(potentials, "xy", -3.07218912)
    
def visualize_potential(potentials, plane, posi=0.0):
    # Extract the coordinates and potential values from the potentials array
    x = potentials[:, 0]
    y = potentials[:, 1]
    z = potentials[:, 2]
    potential = potentials[:, 3]

    # print the min x y z and largest x y z in the potential
    print("x range", min(x), max(x))
    print("y range", min(y), max(y))
    print("z range", min(z), max(z))

    # Select the points in the specified plane
    if plane == "xy":
        plane_points = abs(z - posi) < 0.5
        xlabel = "X"
        ylabel = "Y"
    elif plane == "xz":
        plane_points = abs(y - posi) < 1e-8
        xlabel = "X"
        ylabel = "Z"
    elif plane == "yz":
        plane_points = abs(x - posi) < 1e-8
        xlabel = "Y"
        ylabel = "Z"
    else:
        raise ValueError("Invalid plane specified. Choose 'xy', 'xz', or 'yz'.")

    print(plane_points)
    plt.scatter(x[plane_points], y[plane_points], c=np.log(potential[plane_points]+1), cmap="coolwarm")
    plt.colorbar(label="Potential")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title("Potential in the {} plane".format(plane.upper()))
    plt.savefig("potential.png")

def test_vector_potential():
    potential_file = "./zeolites_potentials/ABW-0.txt"
    potentials = load_potential(potential_file)

    # speed test
    import time
    start = time.time()
    for _ in range(1):
        result = get_vector_potential(
            potentials, 
            [3.2514, 3.6717, 1.1158], 
            [0.0, 0.0, 1.0], 
            length=5.0, 
            numbers=15, 
            cylinder_r=2.0, 
            sample_numbers=5000)
    end = time.time()
    print(end - start)
    print(result)
    
    visualize_potential(potentials, "xy")


def rebuild_potentials(
        potential_file_root="./zeolites_potentials/", grid_size=0.1 ,save_path="./zeolites_potentials_rebuild/"):

    # 1. analysis the min and max of x y z in all potentials
    min_x = float('inf')
    min_y = float('inf')
    min_z = float('inf')
    max_x = float('-inf')
    max_y = float('-inf')
    max_z = float('-inf')

    for filename in tqdm(os.listdir(potential_file_root)):
        if filename.endswith(".txt"):
            with open(os.path.join(potential_file_root, filename), 'r') as file:
                for line in file:
                    x, y, z, _, _ = line.split()
                    x = float(x)
                    y = float(y)
                    z = float(z)
                    min_x = min(min_x, x)
                    min_y = min(min_y, y)
                    min_z = min(min_z, z)
                    max_x = max(max_x, x)
                    max_y = max(max_y, y)
                    max_z = max(max_z, z)

    # 2. for each potential put them to the large 3D cube with min and max of x y z
    x_length = int((max_x - min_x) / grid_size) + 1
    y_length = int((max_y - min_y) / grid_size) + 1
    z_length = int((max_z - min_z) / grid_size) + 1

    for filename in tqdm(os.listdir(potential_file_root)):
        if filename.endswith(".txt"):
            potentials = np.zeros((x_length, y_length, z_length))
            with open(os.path.join(potential_file_root, filename), 'r') as file:
                for line in file:
                    x, y, z, potential, _ = line.split()
                    x = float(x)
                    y = float(y)
                    z = float(z)
                    potential = float(potential)
                    x_index = int((x - min_x) / grid_size)
                    y_index = int((y - min_y) / grid_size)
                    z_index = int((z - min_z) / grid_size)
                    potentials[x_index, y_index, z_index] = potential

            np.save(os.path.join(save_path, filename.split(".")[0] + ".npy"), potentials)

# rebuild_potentials()
# test_potential()
# test_vector_potential()

# if __name__ == "__main__":
#     import pandas as pd
#     from tqdm import tqdm
#     df = pd.read_csv('zeolite_cif_with_potentials.csv')
#     from pymatgen.core import Element, Structure
#     cifs = df['cif']
#     for i, cif_str in enumerate(tqdm(cifs)):
#         structure = Structure.from_str(cif_str, fmt="cif")
#         position = cart_coords[nodes_id]

