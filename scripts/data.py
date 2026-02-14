from torch_geometric.data import Data, Dataset
import torch
from tqdm import tqdm
import numpy as np
from pymatgen.core import Structure
from utils import get_element_onehot, find_neighbor_atoms
from utils import get_evenly_spaced_points, shrink_structure

critical_neighbours_num = 2

def _parse_cif_to_structure(cif_text: str) -> Structure:
    """Parse CIF text to Structure and shrink it. Used by multiprocessing pool."""
    structure = Structure.from_str(cif_text, fmt="cif")
    return shrink_structure(structure)


def build_pyg_data_one_site(neighbours, atom_types, targets=0, batch=None, name=None):
    """
    Build a single PYG Data object from neighbors, atom types, and targets.
    """
    assert len(neighbours) == len(atom_types)
    assert len(neighbours) > critical_neighbours_num, "Neighbours list must have more than 2 elements."

    if batch is None:
        batch = torch.zeros(len(neighbours), dtype=torch.long)

    x = torch.tensor(atom_types, dtype=torch.float32)
    batch_lens = torch.tensor([len(x)])

        
    return Data(
        x=torch.tensor(atom_types, dtype=torch.float32),
        pos=torch.tensor(neighbours, dtype=torch.float32),
        y=torch.tensor([targets], dtype=torch.float32),
        batch=batch,
        # batch_change_mark=torch.tensor([0, len(neighbours)], dtype=torch.long),
        structure_sites_length=1,
        name=name,
        natoms = batch_lens,
        atomic_numbers = torch.argmax(x, dim=1)
    )

def build_data_list(structure, step_size, element_list, radius=5.0, return_site_length=False):
    '''
    Only support orthogonal lattice for now.
    '''
    lattice_abc = structure.lattice.abc
    # step_size = 0.3
    step_nums = np.array(lattice_abc) / step_size
    points_x = np.linspace(0, lattice_abc[0] - step_size, step_nums[0].astype(int))
    points_y = np.linspace(0, lattice_abc[1] - step_size, step_nums[1].astype(int))
    points_z = np.linspace(0, lattice_abc[2] - step_size, step_nums[2].astype(int))
    points = []
    for i in range( step_nums[0].astype(int)):
        for j in range( step_nums[1].astype(int)):
            for k in range( step_nums[2].astype(int)):
                pos = [points_x[i], points_y[j], points_z[k]]
                points.append(pos)

    # print("Total points:", len(points))
    neighbors_coords, neighbors_elements = find_neighbor_atoms(structure, points, radius, verbose=True)
    points = np.array(points)
    
    site_length = len(points)
    
    mask = [len(neighbors_elements[i]) > critical_neighbours_num for i in range(len(neighbors_elements))]
    neighbors_coords = [neighbors_coords[i] for i in range(len(neighbors_coords)) if mask[i]]
    neighbors_elements = [neighbors_elements[i] for i in range(len(neighbors_elements)) if mask[i]]
    points = points[mask]
    points = points.tolist()
    center_list = points

    data_list = []
    for i, (coords, elements) in enumerate(tqdm(zip(neighbors_coords, neighbors_elements))):
        atom_types = [get_element_onehot(element, element_list) for element in elements]
        data = build_pyg_data_one_site(coords, atom_types)
        data_list.append(data)
    
    if return_site_length:
        return data_list, center_list, site_length
    else:
        return data_list, center_list

def build_data_list_in_frac(structure, step_size, element_list, radius=5.0, return_site_length=False):
    '''
    Support both orthogonal and non-orthogonal lattices.
    The step_size is in Cartesian space.
    '''
    # lattice = structure.lattice
    # # Compute number of steps in each direction based on Cartesian step size
    # n_steps = [
    #     int(np.ceil(lattice.a / step_size)),
    #     int(np.ceil(lattice.b / step_size)),
    #     int(np.ceil(lattice.c / step_size)),
    # ]
    # # Fractional step sizes
    # frac_steps = [1.0 / n for n in n_steps]
    # frac_points_x = np.linspace(0, 1 - frac_steps[0], n_steps[0])
    # frac_points_y = np.linspace(0, 1 - frac_steps[1], n_steps[1])
    # frac_points_z = np.linspace(0, 1 - frac_steps[2], n_steps[2])
    # points = []
    # for i in range(n_steps[0]):
    #     for j in range(n_steps[1]):
    #         for k in range(n_steps[2]):
    #             frac = [frac_points_x[i], frac_points_y[j], frac_points_z[k]]
    #             cart = lattice.get_cartesian_coords(frac)
    #             points.append(cart)

    points = get_evenly_spaced_points(structure, step_size)

    print("Total points:", len(points))
    neighbors_coords, neighbors_elements = find_neighbor_atoms(structure, points, radius, verbose=True)
    points = np.array(points)
    
    site_length = len(points)
        
    mask = [len(neighbors_elements[i]) > critical_neighbours_num for i in range(len(neighbors_elements))]
    neighbors_coords = [neighbors_coords[i] for i in range(len(neighbors_coords)) if mask[i]]
    neighbors_elements = [neighbors_elements[i] for i in range(len(neighbors_elements)) if mask[i]]
    points = points[mask]
    points = points.tolist()
    center_list = points

    data_list = []
    for i, (coords, elements) in enumerate(tqdm(zip(neighbors_coords, neighbors_elements))):
        atom_types = [get_element_onehot(element, element_list) for element in elements]
        data = build_pyg_data_one_site(coords, atom_types)
        data_list.append(data)
        
    if return_site_length:
        return data_list, center_list, site_length
    else:
        return data_list, center_list
        
class MOFDataset(Dataset):
    def __init__(self, neighbor_lists, atom_types, targets, names, cifs, element_lists=None, centers=None):

        batches = []
        structure_sites_lengths = []
        for neighbor_list, atom_type in zip(neighbor_lists, atom_types):
            assert len(neighbor_list) == len(atom_type)
            for neighbors, atoms in zip(neighbor_list, atom_type):
                assert neighbors.shape[0] == atoms.shape[0]

        print("Converting to tensor...")
        neighbor_lists_ = []
        atom_types_ = []
        for i, neighbors in enumerate(tqdm(neighbor_lists)):  # structure-wise
            structure_sites_lengths.append(len(neighbors))
            del_idx = []
            for j, neighbor in enumerate(neighbors):  # site-wise

                # if atom insite the site is less than 2, skip and just take the value as 0
                if not neighbor.shape[0] > critical_neighbours_num:
                    # print(f"Site {j} in structure {i} has less than 2 neighbors")
                    del_idx.append(j)
                    continue
                
                # implement the PYG batching manually
                assert len(neighbor) == len(neighbor_lists[i][j])
                if len(batches) <= i:
                    batches.append(torch.full((len(neighbor), ), 0))
                    neighbor_lists_.append(torch.tensor(
                        neighbor_lists[i][j], dtype=torch.float32))
                    atom_types_.append(torch.tensor(
                        atom_types[i][j], dtype=torch.float32))
                else:
                    site_count = batches[i].max() + 1
                    batches[i] = torch.cat(
                        [batches[i], torch.full((len(neighbor), ), site_count)])
                    neighbor_lists_[i] = torch.cat([neighbor_lists_[i], torch.tensor(
                        neighbor_lists[i][j], dtype=torch.float32)], dim=0)
                    atom_types_[i] = torch.cat([atom_types_[i], torch.tensor(
                        atom_types[i][j], dtype=torch.float32)], dim=0)
            if centers is not None and len(del_idx) > 0:
                centers[i] = [centers[i][k] for k in range(len(centers[i])) if k not in del_idx]
        
        if centers is not None:
            self.centers = centers
                

        batch_change_marks = []
        for i in tqdm(range(len(batches))):
            assert batches[i].shape[0] == neighbor_lists_[i].shape[0]
            assert batches[i].shape[0] == atom_types_[i].shape[0]
            # get the indices where the batch changes
            # e.g. batches[i] is [0,0,1,1,2,2,2,3,3,3,3] -> batch_change_marks[i] is [0, 2, 4, 7]
            batch_change_marks.append(
                torch.cat(
                    [torch.tensor([0]), torch.nonzero(
                        batches[i][1:] != batches[i][:-1], as_tuple=False).view(-1) + 1]
                )
            )
            assert batch_change_marks[i][-1] < batches[i].shape[0]
            if i == 0:
                print("batch_change_marks[0]", batch_change_marks[0])
                print("batches[0]", batches[0][:100])

        targets = torch.tensor(targets, dtype=torch.float32)
        self.data = []
        
        assert len(names) == len(neighbor_lists_)
        assert len(cifs) == len(neighbor_lists_)
        self.names = names
        self.cifs = cifs
        self._structures_cache = None  # Lazy-loaded via prepare_structures()
        self.data = []
        for i, neighbors in enumerate(neighbor_lists_):
            data_obj = Data(
                x=atom_types_[i],
                pos=neighbors,
                y=targets[i],
                batch=batches[i],
                batch_=batches[i].clone(),
                structure_sites_length=structure_sites_lengths[i],
                batch_change_mark=batch_change_marks[i],
                name=names[i],
                cif=cifs[i]
            )
            # NOTE: structure is attached dynamically in __getitem__ to avoid
            # PyG Data serialization converting Structure to list of PeriodicSite
            self.data.append(data_obj)
                
        if element_lists is not None:
            self.element_lists = element_lists
        self.device = 'cpu'

    def data_shuffle(self):
        shuffled_indices = torch.randperm(len(self.data), device=self.device)
        self.data = [self.data[i] for i in shuffled_indices]
        if self.names is not None:
            self.names = [self.names[i] for i in shuffled_indices]
        if self._structures_cache is not None:
            self._structures_cache = [self._structures_cache[i] for i in shuffled_indices]

    def check_invaild(self):
        for i, batch in enumerate(tqdm(self.data)):
            y_invalid = torch.isnan(batch.y) | torch.isinf(batch.y)
            x_invalid = torch.isnan(batch.x).any(
                dim=1) | torch.isinf(batch.x).any(dim=1)
            pos_invalid = torch.isnan(batch.pos).any(
                dim=1) | torch.isinf(batch.pos).any(dim=1)
            # len_invalid = batch.batch_change_mark[1:] - batch.batch_change_mark[:-1] < 3
            invalid = y_invalid | x_invalid | pos_invalid
            if invalid.any():
                name = self.names[i] if self.names is not None else i
                print(f"Invalid data in batch {i}")
                print(f"Name: {name}")
                print(f"y_invalid: {y_invalid.sum()}")
                print(f"x_invalid: {x_invalid.sum()}")
                print(f"pos_invalid: {pos_invalid.sum()}")
                # print(f"len_invalid: {len_invalid.sum()}")
                print()

    def make_cuda(self):
        for i, batch in enumerate(self.data):
            self.data[i] = batch.to("cuda")
        self.device = 'cuda'

    def __len__(self):
        return len(self.data)

    def prepare_structures(self):
        """
        Parse CIF strings to build Structure objects for each data point.
        Call this before training if you need structure-based augmentation.
        """
        import multiprocessing as mp
        
        num_workers = max(1, mp.cpu_count()// 2 - 1) 
        print(f"Preparing structures from CIF using {num_workers} workers...")
        
        # Collect all CIF texts
        cif_texts = [data_obj.cif for data_obj in self.data]
        
        # Use multiprocessing pool
        with mp.Pool(num_workers) as pool:
            self._structures_cache = list(tqdm(
                pool.imap(_parse_cif_to_structure, cif_texts),
                total=len(cif_texts),
                desc="Parsing CIFs"
            ))
        
        print(f"Prepared {len(self._structures_cache)} structures.")

    def __getitem__(self, index):
        return self.data[index]

    def get_item_by_name(self, name):
        assert self.names is not None
        return self.data[self.names.index(name)]

    def get_structure_by_name(self, name):
        """Get cached Structure by name. Returns None if not found or not prepared."""
        if self._structures_cache is None or self.names is None:
            return None
        try:
            idx = self.names.index(name)
            return self._structures_cache[idx]
        except ValueError:
            return None
    
    def get_centers(self, index):
        return self.centers[index]


class TDAtomGraphDataset(Dataset):
    def __init__(self, positions, atom_types, targets, names, structures, element_list=None):
        self.data = []
        for i in range(len(names)):
            cell = torch.tensor(structures[i].lattice.matrix)
            self.data.append(
                Data(
                    pos=torch.tensor(positions[i]),
                    x=torch.tensor(atom_types[i]),
                    y=torch.tensor(targets[i]),
                    name=names[i],
                    cell=cell,
                )
            )
        if element_list is not None:
            self.element_lists = element_list
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        return self.data[index]