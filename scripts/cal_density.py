from ase.atoms import Cell
import numpy as np
from pymatgen.core import Structure, Site
from functools import partial
from pymatgen.analysis.diffusion.aimd.rdf import RadialDistributionFunction, RadialDistributionFunctionFast
import os
import re

def extract_gcmc_output(file_path, atom_type):
    with open(file_path, 'r') as file:
        lines = file.readlines()

    crystal_parameters = None
    cell_expand_times = None
    frames = []
    current_frame = []

    # extract the cell expand times from the file name
    # for example, if the file name is "Movie_BPH-0_3.3.3_298.000000_100000.000000_component_N2_0.pdb"
    # the cell expand times are 3, 3, 3, query it with the regex number.number.number
    file_name = file_path.split("/")[-1]
    file_name_parts = file_name.split("_")
    for part in file_name_parts:
        if re.search(r'(\d)\.(\d)\.(\d)', part):
            cell_expand_times = [int(x) for x in part.split(".")]
            break
    
    for line in lines:
        if line.startswith("CRYST1"):
            crystal_parameters = [float(x) for x in line.split()[1:7]]
        elif line.startswith("MODEL"):
            if current_frame:
                frames.append(current_frame)
                current_frame = []
        elif line.startswith("ATOM") and f" {atom_type} " in line:
            atom_position = [float(x) for x in line.split()[4:7]]
            current_frame.append(atom_position)
        elif line.startswith("ENDMDL"):
            if current_frame:
                frames.append(current_frame)
                current_frame = []

    return crystal_parameters, frames, cell_expand_times

def query_density_in_sphere(center, radius, crystal_parameters, frames, cell_expand_times, remove_overlap=True):
    
    cell_vectors = Cell.fromcellpar(crystal_parameters, ab_normal=(0, 0, 1)).array
    primary_cell = np.array([
        cell_vectors[0] / cell_expand_times[0],
        cell_vectors[1] / cell_expand_times[1],
        cell_vectors[2] / cell_expand_times[2],
    ])

    # 1. get all the image of the center and obtain centers
    centers = []
    for i in range(cell_expand_times[0]):
        for j in range(cell_expand_times[1]):
            for k in range(cell_expand_times[2]):
                shift = i * primary_cell[0] + j * primary_cell[1] + k * primary_cell[2]
                centers.append(np.array(center) + shift)

    if remove_overlap:
       for i in range(len(centers)):
            if centers[i] is None:
                continue
            for j in range(i+1, len(centers)):
                if centers[j] is None:
                    continue
                if np.linalg.norm(centers[i] - centers[j]) < 2 * radius:
                    centers[j] = None
       centers = [x for x in centers if x is not None]

    # 2. obtain the atoms count in the sphere in each frame, the atom position is in the extended cell
    # the center is in the unit cell, so we need to convert it to the extended cell
    atom_list = None
    atoms_count = 0
    for frame in frames:
        if len(frame) == 0:
            continue

        if atom_list is None:
            atom_list = np.array(frame)
        else:
            atom_list = np.concatenate((atom_list, frame), axis=0)

    if atom_list is None:
        frame_atom_count = 0
        return 0, centers, 0, 0
    else:  
        frame_atom_count = atom_list.shape[0]

    pesudo_structure = Structure(
        lattice=cell_vectors,
        species=["N"] * frame_atom_count,
        coords=atom_list,
        coords_are_cartesian=True
    )
    for center in centers:
        center_site = Site("Xe", center)
        atoms_count += len(pesudo_structure.get_neighbors(center_site, radius, include_image=True)) / len(frames)

    # 3. calculate the volume of all the image spheres, considering overlaps and boundary effects
    one_sphere_volume = 4/3 * np.pi * radius**3

    # Calculate the effective volume of the spheres within the extended cell
    effective_volume = len(centers) * one_sphere_volume

    # 4. calculate the density in the sphere in each frame
    density = atoms_count / effective_volume # sample per A^3
    # Angstrom to L conversion : 1 A^3 = 1e-27 L
    density_in_mol_L = density / 6.022e23 * 1e27 # mol/L

    return atoms_count, centers, density, density_in_mol_L

def query_density_in_shell(center, radius_inner, radius_outer, crystal_parameters, frames, cell_expand_times, remove_overlap=True):
    
    cell_vectors = Cell.fromcellpar(crystal_parameters, ab_normal=(0, 0, 1)).array
    primary_cell = np.array([
        cell_vectors[0] / cell_expand_times[0],
        cell_vectors[1] / cell_expand_times[1],
        cell_vectors[2] / cell_expand_times[2],
    ])
    
    # get all the image of the center and obtain centers
    centers = []
    for i in range(cell_expand_times[0]):
        for j in range(cell_expand_times[1]):
            for k in range(cell_expand_times[2]):
                shift = i * primary_cell[0] + j * primary_cell[1] + k * primary_cell[2]
                centers.append(np.array(center) + shift)

    if remove_overlap: # use radius_outer to remove overlap
        for i in range(len(centers)):
            if centers[i] is None:
                continue
            for j in range(i+1, len(centers)):
                if centers[j] is None:
                    continue
                if np.linalg.norm(centers[i] - centers[j]) < 2 * radius_outer:
                    centers[j] = None
        centers = [x for x in centers if x is not None]

    atom_list = None

    for frame in frames:
        if len(frame) == 0:
            continue

        if atom_list is None:
            atom_list = np.array(frame)
        else:
            atom_list = np.concatenate((atom_list, frame), axis=0)
    if atom_list is None:
        frame_atom_count = 0
        return 0, centers, 0, 0
    else:  
        frame_atom_count = atom_list.shape[0]

    pesudo_structure = Structure(
        lattice=cell_vectors,
        species=["N"] * frame_atom_count,
        coords=atom_list,
        coords_are_cartesian=True
    )

    atoms_count_inner = 0
    atoms_count_outer = 0
    for center in centers:
        center_site = Site("Xe", center)
        atoms_count_inner += len(pesudo_structure.get_neighbors(center_site, radius_inner, include_image=True)) / len(frames)
        atoms_count_outer += len(pesudo_structure.get_neighbors(center_site, radius_outer, include_image=True)) / len(frames)
        
    atoms_count = atoms_count_outer - atoms_count_inner

    # calculate the volume of all the image spheres, considering overlaps and boundary effects
    one_sphere_volume = 4/3 * np.pi * (radius_outer**3 - radius_inner**3)

    # Calculate the effective volume of the spheres within the extended cell
    effective_volume = len(centers) * one_sphere_volume # here, when the overlap is negligible, it equals to the volume of detected spheres

    # calculate the density in the sphere in each frame
    density = atoms_count / effective_volume # sample per A^3
    # Angstrom to L conversion : 1 A^3 = 1e-27 L
    density_in_mol_L = density / 6.022e23 * 1e27 # mol/L

    return atoms_count, centers, density, density_in_mol_L

def query_rdf_in_center(center, max_radius, crystal_parameters, frames, cell_expand_times, atom_type, ngrid=101, return_cn=False):
    cell_vectors = Cell.fromcellpar(crystal_parameters, ab_normal=(0, 0, 1)).array
    primary_cell = np.array([
        cell_vectors[0] / cell_expand_times[0],
        cell_vectors[1] / cell_expand_times[1],
        cell_vectors[2] / cell_expand_times[2],
    ])
    
    # 1. get all the image of the center and obtain centers
    centers = []
    for i in range(cell_expand_times[0]):
        for j in range(cell_expand_times[1]):
            for k in range(cell_expand_times[2]):
                shift = i * primary_cell[0] + j * primary_cell[1] + k * primary_cell[2]
                centers.append(np.array(center) + shift)
    

    atom_list = None
    for frame in frames:
        if atom_list is None:
            atom_list = np.array(frame)
        else:
            atom_list = np.concatenate((atom_list, frame), axis=0)
    if atom_list is None:
        frame_atom_count = 0
    else:
        frame_atom_count = atom_list.shape[0]

    atom_list = np.concatenate((atom_list, np.array(centers)), axis=0)
    pesudo_structure = Structure(
        lattice=cell_vectors,
        species=[atom_type] * frame_atom_count + ["Xe"] * len(centers),
        coords=atom_list,
        coords_are_cartesian=True
    )
    
    rdf_func = RadialDistributionFunctionFast(structures=[pesudo_structure], ngrid=ngrid, rmax=max_radius, sigma=0.2)
    
    r, rdf = rdf_func.get_rdf("Xe", atom_type)

    if return_cn:
        r, cn = rdf_func.get_coordination_number("Xe", atom_type)
        return r, rdf, cn

    else:
        return r, rdf

            
