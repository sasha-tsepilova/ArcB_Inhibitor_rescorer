from dataclasses import dataclass
import numpy as np
from ripser import ripser


@dataclass
class PersistenceResult:
    h0: np.ndarray 
    h1: np.ndarray


def _clean_diagram(dgm: np.ndarray) -> np.ndarray:
    """Keep only finite (birth, death) pairs and guarantee (K, 2) float64 shape."""
    dgm = np.asarray(dgm, dtype=np.float64)
    if dgm.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    finite_mask = np.isfinite(dgm[:, 0]) & np.isfinite(dgm[:, 1])
    cleaned = dgm[finite_mask]
    return cleaned.reshape(-1, 2)


def compute_persistence_diagrams(
    coords: np.ndarray,
    maxdim: int = 1,
    thresh: float = np.inf,
) -> PersistenceResult:
    """Compute finite H0 and H1 Vietoris-Rips persistence diagrams from (N, 3) coords."""
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) < 2:
        raise ValueError("coords must be an (N, 3) array with at least 2 points.")

    dgms = ripser(coords, maxdim=maxdim, thresh=thresh)["dgms"]
    h0 = _clean_diagram(dgms[0])
    h1 = _clean_diagram(dgms[1]) if maxdim >= 1 and len(dgms) > 1 else np.empty((0, 2), dtype=np.float64)

    return PersistenceResult(h0=h0, h1=h1)