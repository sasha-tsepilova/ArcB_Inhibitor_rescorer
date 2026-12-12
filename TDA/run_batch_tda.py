from __future__ import annotations

import argparse
from pathlib import Path
import time
import pandas as pd

from homology_core import compute_persistence_diagrams
from interface_core import extract_interface_from_coords
from load_vina_pose import VinaPosePair, build_pose_pair, load_receptor_heavy_coords
from tda_features_core import vectorize_diagrams


def process_single_pose(
    pose_path: Path,
    base_receptor_coords: np.ndarray,
    cutoff: float,
    is_flexible: bool,
    thresh: float,
) -> dict[str, float | str]:
    pair: VinaPosePair = build_pose_pair(
        pose_pdbqt=pose_path,
        base_receptor_coords=base_receptor_coords,
        is_flexible=is_flexible,
    )
    interface = extract_interface_from_coords(
        prot_coords=pair.prot_coords,
        lig_coords=pair.lig_coords,
        cutoff=cutoff,
    )
    dgms = compute_persistence_diagrams(
        coords=interface.interface_coords,
        maxdim=1,
        thresh=thresh,
    )
    feats = vectorize_diagrams(h0=dgms.h0, h1=dgms.h1)
    return {"ligand_id": pair.ligand_id, **feats}


def run_batch(
    receptor_pdbqt: Path,
    poses_dir: Path,
    out_csv: Path,
    cutoff: float = 6.0,
    is_flexible: bool = False,
    thresh: float = float("inf"),
    limit: int | None = None,
) -> None:
    if not receptor_pdbqt.exists():
        raise FileNotFoundError(f"Receptor .pdbqt not found: {receptor_pdbqt}")
    if not poses_dir.exists():
        raise FileNotFoundError(f"Poses directory not found: {poses_dir}")

    pose_files = sorted(poses_dir.glob("*.pdbqt"))
    if limit is not None:
        pose_files = pose_files[:limit]
    if not pose_files:
        raise ValueError(f"No .pdbqt files found in {poses_dir}")

    t0 = time.perf_counter()
    base_receptor_coords = load_receptor_heavy_coords(receptor_pdbqt)
    print(f"Loaded receptor '{receptor_pdbqt.name}': {len(base_receptor_coords)} heavy atoms")
    print(f"Processing {len(pose_files)} pose(s) | cutoff={cutoff} Å | flexible={is_flexible}")

    rows: list[dict[str, float | str]] = []
    failures: list[dict[str, str]] = []

    for idx, pose_path in enumerate(pose_files, start=1):
        try:
            row = process_single_pose(
                pose_path=pose_path,
                base_receptor_coords=base_receptor_coords,
                cutoff=cutoff,
                is_flexible=is_flexible,
                thresh=thresh,
            )
            rows.append(row)
        except Exception as exc:  # noqa: BLE001 - log & isolate bad poses in batch runs
            failures.append({"ligand_id": pose_path.stem, "file": pose_path.name, "error": str(exc)})

        if idx % 25 == 0 or idx == len(pose_files):
            print(f"  [{idx}/{len(pose_files)}] ok={len(rows)} failed={len(failures)}")

    if not rows:
        raise RuntimeError("All poses failed; no feature CSV written.")

    df = pd.DataFrame(rows)
    assert not df.isna().any().any(), "Unexpected NaNs in batch TDA features!"
    assert df["ligand_id"].is_unique, "Duplicate ligand_id values detected!"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    elapsed = time.perf_counter() - t0
    print(f"\nSaved {out_csv} | shape={df.shape} | elapsed={elapsed:.2f}s")

    if failures:
        fail_csv = out_csv.parent / "failed_poses.csv"
        pd.DataFrame(failures).to_csv(fail_csv, index=False)
        print(f"WARNING: {len(failures)} pose(s) failed. Details written to {fail_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch TDA feature extraction for Vina poses.")
    parser.add_argument("--receptor", type=Path, required=True, help="Path to prepared receptor .pdbqt")
    parser.add_argument("--poses-dir", type=Path, required=True, help="Directory containing docked *.pdbqt")
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/task_2_5/tda_features.csv"))
    parser.add_argument("--cutoff", type=float, default=6.0, help="Interface cutoff radius in Angstroms")
    parser.add_argument("--flexible", action="store_true", help="Include BEGIN_RES/END_RES flex atoms")
    parser.add_argument("--thresh", type=float, default=float("inf"), help="Ripser max filtration radius")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for quick smoke tests")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch(
        receptor_pdbqt=args.receptor,
        poses_dir=args.poses_dir,
        out_csv=args.out_csv,
        cutoff=args.cutoff,
        is_flexible=args.flexible,
        thresh=args.thresh,
        limit=args.limit,
    )