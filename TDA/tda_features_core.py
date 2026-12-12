import numpy as np


def _persistence_entropy(lifetimes: np.ndarray) -> float:
    """Shannon entropy of normalized lifetimes; returns 0.0 for empty/zero diagrams."""
    total = float(np.sum(lifetimes))
    if len(lifetimes) == 0 or total <= 0.0:
        return 0.0
    p = lifetimes / total
    p = p[p > 0.0]
    return float(-np.sum(p * np.log(p)))


def _h0_1d_image(
    h0: np.ndarray,
    death_range: tuple[float, float] = (0.5, 5.0),
    n_bins: int = 10,
    sigma: float = 0.25,
) -> np.ndarray:
    """1D Gaussian-smoothed density of H0 death times (weighted by death/lifetime)."""
    grid = np.linspace(death_range[0], death_range[1], n_bins)
    if len(h0) == 0:
        return np.zeros(n_bins, dtype=np.float64)

    deaths = h0[:, 1]
    diff = grid[None, :] - deaths[:, None]
    kernels = np.exp(-0.5 * (diff / sigma) ** 2)
    return np.sum(deaths[:, None] * kernels, axis=0)


def _h1_persistence_image(
    h1: np.ndarray,
    birth_range: tuple[float, float] = (1.0, 5.5),
    pers_range: tuple[float, float] = (0.0, 2.0),
    resolution: tuple[int, int] = (6, 6),
    sigma: float = 0.25,
) -> np.ndarray:
    """2D Persistence Image in (birth, persistence) coordinates, weighted by persistence."""
    nx, ny = resolution
    if len(h1) == 0:
        return np.zeros((ny, nx), dtype=np.float64)

    births = h1[:, 0]
    pers = np.maximum(h1[:, 1] - h1[:, 0], 0.0)

    bx = np.linspace(birth_range[0], birth_range[1], nx)
    py = np.linspace(pers_range[0], pers_range[1], ny)
    gx, gy = np.meshgrid(bx, py)

    img = np.zeros((ny, nx), dtype=np.float64)
    for b, p in zip(births, pers):
        if p <= 0.0:
            continue
        img += p * np.exp(-0.5 * (((gx - b) ** 2 + (gy - p) ** 2) / (sigma ** 2)))
    return img


def vectorize_diagrams(h0: np.ndarray, h1: np.ndarray) -> dict[str, float]:
    """Convert finite (h0, h1) persistence diagrams into a flat, NaN-free feature dict."""
    h0 = np.asarray(h0, dtype=np.float64).reshape(-1, 2) if np.size(h0) else np.empty((0, 2))
    h1 = np.asarray(h1, dtype=np.float64).reshape(-1, 2) if np.size(h1) else np.empty((0, 2))

    h0_life = h0[:, 1] - h0[:, 0] if len(h0) else np.array([], dtype=np.float64)
    h1_life = h1[:, 1] - h1[:, 0] if len(h1) else np.array([], dtype=np.float64)

    feats: dict[str, float] = {
        "h0_count": float(len(h0)),
        "h0_covalent_count": float(np.sum(h0_life <= 1.8)) if len(h0) else 0.0,
        "h0_noncov_count": float(np.sum((h0_life > 2.2) & (h0_life <= 4.8))) if len(h0) else 0.0,
        "h0_life_sum": float(np.sum(h0_life)) if len(h0) else 0.0,
        "h0_life_mean": float(np.mean(h0_life)) if len(h0) else 0.0,
        "h0_life_std": float(np.std(h0_life)) if len(h0) else 0.0,
        "h0_life_max": float(np.max(h0_life)) if len(h0) else 0.0,
        "h0_entropy": _persistence_entropy(h0_life),
        "h1_count": float(len(h1)),
        "h1_cov_ring_count": float(np.sum((h1[:, 0] <= 1.8) & (h1[:, 1] <= 3.0))) if len(h1) else 0.0,
        "h1_intermol_count": float(np.sum(h1[:, 0] > 2.2)) if len(h1) else 0.0,
        "h1_life_sum": float(np.sum(h1_life)) if len(h1) else 0.0,
        "h1_life_mean": float(np.mean(h1_life)) if len(h1) else 0.0,
        "h1_life_std": float(np.std(h1_life)) if len(h1) else 0.0,
        "h1_life_max": float(np.max(h1_life)) if len(h1) else 0.0,
        "h1_birth_mean": float(np.mean(h1[:, 0])) if len(h1) else 0.0,
        "h1_death_max": float(np.max(h1[:, 1])) if len(h1) else 0.0,
        "h1_entropy": _persistence_entropy(h1_life),
    }

    pi_h0 = _h0_1d_image(h0)
    for i, val in enumerate(pi_h0):
        feats[f"pi_h0_{i:02d}"] = float(val)

    pi_h1 = _h1_persistence_image(h1)
    for i, val in enumerate(pi_h1.ravel()):
        feats[f"pi_h1_{i:02d}"] = float(val)

    for k, v in feats.items():
        if not np.isfinite(v):
            raise ValueError(f"Non-finite feature {k}={v}")

    return feats