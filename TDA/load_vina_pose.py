from dataclasses import dataclass
from pathlib import Path
import numpy as np


HYDROGEN_TYPES = {"H", "HD"}


@dataclass
class VinaPosePair:
    ligand_id: str
    prot_coords: np.ndarray
    lig_coords: np.ndarray


def _parse_heavy_xyz_from_lines(lines: list[str]) -> np.ndarray:
    coords: list[list[float]] = []
    for line in lines:
        if not line.startswith(("ATOM", "HETATM")):
            continue
        ad_type = line[77:79].strip().upper()
        if ad_type in HYDROGEN_TYPES or ad_type.startswith("G"):
            continue
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        coords.append([x, y, z])
    return np.asarray(coords, dtype=np.float64).reshape(-1, 3)


def load_receptor_heavy_coords(receptor_pdbqt: Path) -> np.ndarray:
    """Load heavy-atom coordinates from a prepared rigid receptor .pdbqt."""
    with open(receptor_pdbqt, "r", encoding="utf-8", errors="ignore") as f:
        coords = _parse_heavy_xyz_from_lines(f.readlines())
    if len(coords) == 0:
        raise ValueError(f"No heavy atoms found in receptor: {receptor_pdbqt}")
    return coords


def extract_model1_heavy_coords(pose_pdbqt: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (lig_coords, flex_coords) from the first MODEL block of a Vina output .pdbqt."""
    model1_lines: list[str] = []
    in_model = False
    saw_any_model = False

    with open(pose_pdbqt, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MODEL"):
                if saw_any_model:
                    break
                in_model = True
                saw_any_model = True
                continue
            if line.startswith("ENDMDL") and in_model:
                break
            if in_model or not saw_any_model:
                model1_lines.append(line)

    lig_lines: list[str] = []
    flex_lines: list[str] = []
    in_flex = False

    for line in model1_lines:
        if line.startswith("BEGIN_RES"):
            in_flex = True
            continue
        if line.startswith("END_RES"):
            in_flex = False
            continue
        (flex_lines if in_flex else lig_lines).append(line)

    lig_coords = _parse_heavy_xyz_from_lines(lig_lines)
    flex_coords = _parse_heavy_xyz_from_lines(flex_lines)
    if len(lig_coords) == 0:
        raise ValueError(f"No ligand heavy atoms found in MODEL 1 of: {pose_pdbqt}")
    return lig_coords, flex_coords


def build_pose_pair(
    pose_pdbqt: Path,
    base_receptor_coords: np.ndarray,
    is_flexible: bool = False,
) -> VinaPosePair:
    """Assemble (prot_coords, lig_coords) for either rigid or flex."""
    lig_coords, flex_coords = extract_model1_heavy_coords(pose_pdbqt)

    if is_flexible:
        if len(flex_coords) == 0:
            raise ValueError(f"is_flexible=True, but no BEGIN_RES/END_RES atoms in: {pose_pdbqt}")
        prot_coords = np.vstack([base_receptor_coords, flex_coords])
    else:
        prot_coords = base_receptor_coords

    return VinaPosePair(
        ligand_id=pose_pdbqt.stem,
        prot_coords=prot_coords,
        lig_coords=lig_coords,
    )