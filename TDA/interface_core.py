from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree


@dataclass
class InterfaceCloud:
    lig_coords: np.ndarray       
    pocket_coords: np.ndarray     
    interface_coords: np.ndarray 
    is_ligand: np.ndarray
    pocket_indices: np.ndarray


def _assert_no_duplicate_atoms(coords: np.ndarray, label: str, min_dist: float = 0.5) -> None:
    """Catch altloc leaks or double-counted flexible side chains."""
    if len(coords) < 2:
        return
    pairs = cKDTree(coords).query_pairs(r=min_dist)
    if pairs:
        raise ValueError(
            f"Found {len(pairs)} duplicate/overlapping atom pair(s) (< {min_dist} A) "
            f"inside {label}. Check altloc filtering or flexible residue merging."
        )


def extract_interface_from_coords(
    prot_coords: np.ndarray,
    lig_coords: np.ndarray,
    cutoff: float = 6.0,
) -> InterfaceCloud:
    """Extract ligand heavy atoms + all protein heavy atoms within `cutoff` Å."""
    prot_coords = np.asarray(prot_coords, dtype=np.float64)
    lig_coords = np.asarray(lig_coords, dtype=np.float64)

    if prot_coords.ndim != 2 or prot_coords.shape[1] != 3 or len(prot_coords) == 0:
        raise ValueError("prot_coords must be a non-empty (N, 3) array.")
    if lig_coords.ndim != 2 or lig_coords.shape[1] != 3 or len(lig_coords) == 0:
        raise ValueError("lig_coords must be a non-empty (M, 3) array.")

    lig_tree = cKDTree(lig_coords)
    prot_tree = cKDTree(prot_coords)
    hits = lig_tree.query_ball_tree(prot_tree, r=cutoff)
    pocket_idx = np.array(sorted({i for sublist in hits for i in sublist}), dtype=np.int64)

    if len(pocket_idx) == 0:
        raise ValueError(f"No protein heavy atoms found within {cutoff} Å of ligand.")

    pocket_coords = prot_coords[pocket_idx]

    _assert_no_duplicate_atoms(lig_coords, "ligand")
    _assert_no_duplicate_atoms(pocket_coords, "pocket")

    interface_coords = np.vstack([lig_coords, pocket_coords])
    is_ligand = np.zeros(len(interface_coords), dtype=bool)
    is_ligand[: len(lig_coords)] = True

    return InterfaceCloud(
        lig_coords=lig_coords,
        pocket_coords=pocket_coords,
        interface_coords=interface_coords,
        is_ligand=is_ligand,
        pocket_indices=pocket_idx,
    )