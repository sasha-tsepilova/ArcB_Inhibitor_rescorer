# TDA Feature Extraction

Turns docked AutoDock Vina poses (`.pdbqt`) into 64 numeric 3D-shape features per ligand for downstream ML rescoring.

## Why this exists
Vina scores alone match a simple heavy-atom count baseline on Track 1 (AUC 0.61). This module extracts 3D pocket-packing and loop/cavity geometry so ML can test whether binding-site shape adds signal beyond Vina energy and molecule size.

## Files & What Each Does

- **`load_vina_pose.py`** — Reads `MODEL 1` (top pose) from each `.pdbqt` file, pairs it with the rigid receptor, and strips hydrogens (`H`, `HD`) plus Meeko ring-closure glue pseudo-atoms (`G*`) so fake atoms don't corrupt distances.
- **`interface_core.py`** — Uses `cKDTree` to keep only heavy atoms within `6.0 Å` (or `8.0 Å` for ablation) of the ligand (~110–160 atoms) and checks for `< 0.5 Å` duplicate/overlapping atoms. Cutting the pocket shell keeps computation fast and removes distant protein noise.
- **`homology_core.py`** — Runs `ripser` Vietoris-Rips persistent homology (`maxdim=1`) to compute:
  - **H0** (connected components): captures covalent bonds and non-covalent packing distances.
  - **H1** (1D loops): captures aromatic/covalent rings and intermolecular pocket cavities.
  - *(H2 is skipped—too slow and sparse on small pocket shells.)*
- **`tda_features_core.py`** — Converts variable-length H0/H1 diagrams into 64 fixed, NaN-free features per pose:
  - `18` summary stats (`8` H0 + `10` H1: counts, lifetimes, entropies)
  - `10` bins of a 1D Gaussian-smoothed H0 curve (`0.5–5.0 Å`)
  - `36` cells of a `6×6` Gaussian-smoothed H1 Persistence Image (`σ = 0.25 Å`, lifetime-weighted to downweight near-diagonal noise)
- **`run_batch_tda.py`** — Connects all modules above, runs across all `.pdbqt` files in a folder, logs any failed poses, and outputs the feature CSV.

## Usage

```bash
python run_batch_tda.py \
  --receptor path/to/receptor_trim.pdbqt \
  --poses-dir path/to/poses \
  --out-csv outputs/tda_features_6A.csv \
  --cutoff 6.0