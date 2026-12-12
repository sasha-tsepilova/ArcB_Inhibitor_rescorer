# AcrB Efflux Pump Inhibitor Rescoring

A 3-part Structure-Based Drug Design (SBDD) project testing whether 3D topological features of protein–ligand binding pockets improve inhibitor rescoring against the *E. coli* AcrB efflux pump (`4DX5` / `5ENO`) compared to AutoDock Vina alone.

## General Logic

```text
1. Docking (Yaroslava) ──► poses/*.pdbqt ──► 2. TDA (Oleksandra) ──► tda_features.csv ──┐
         │                                                                              ▼
         └──────────────► docking_scores.csv ────────────────────────────► 3. ML & Eval (Veronika)
```

1. **Docking** generates 3D ligand poses inside the AcrB Tight (T) monomer and baseline Vina/Vinardo scores.
2. **TDA** converts each docked 3D protein–ligand interface into a fixed vector of 3D shape, packing, and cavity features.
3. **ML & Evaluation** combines docking scores and TDA features to test whether 3D pocket geometry improves active vs. decoy separation beyond Vina energy and molecule size.

All three parts connect through a single join key: **`ligand_id`**.

---

## Repository Structure

```text
.
├── <docking_folder>/        # Part 1: Receptor prep, ligand prep, Vina docking (TODO: Person 1)
├── TDA/                     # Part 2: 3D pocket extraction & topological feature generation
│   ├── load_vina_pose.py
│   ├── interface_core.py
│   ├── homology_core.py
│   ├── tda_features_core.py
│   ├── run_batch_tda.py
│   └── README.md
└── <ml_folder>/             # Part 3: Splits, baselines, XGBoost rescoring & SHAP (TODO: Person 3)
```

---

## Part 1: Molecular Docking

<!-- TODO (Person 1): Fill in receptor/ligand preparation, docking box setup, dataset composition, and baseline enrichment results. -->

* **Target & Setup:** *TODO*
* **Dataset:** *TODO*
* **Outputs passed downstream:** `receptor_trim.pdbqt`, `poses/<ligand_id>.pdbqt`, and `docking_scores.csv`.

---

## Part 2: Topological Data Analysis (`TDA/`)

### Why it is in this repo
On the Track 1 benchmark, Vina's top-1 score achieves the same ROC-AUC as a simple heavy-atom count (`0.61`). The `TDA/` module extracts pure 3D binding-site geometry—how tightly each docked ligand packs against pocket walls (`H0`) and what rings/cavities form around the interface (`H1`)—so Part 3 can test whether 3D shape carries real predictive signal beyond Vina scores and ligand size.

### What is inside `TDA/`
* **`load_vina_pose.py`** — Parses `MODEL 1` from each docked `.pdbqt` file, pairs it with the rigid receptor, and strips hydrogens (`H`, `HD`) and Meeko ring-closure glue pseudo-atoms (`G*`).
* **`interface_core.py`** — Extracts the local heavy-atom pocket shell (`6.0 Å` primary / `8.0 Å` ablation) via `cKDTree` and checks for `< 0.5 Å` duplicate atoms.
* **`homology_core.py`** — Computes 0D (`H0`) and 1D (`H1`) Vietoris-Rips persistence diagrams using `ripser`.
* **`tda_features_core.py`** — Vectorizes each pose into 64 NaN-free features (18 summary stats, a 10-bin 1D `H0` curve, and a `6×6` `H1` Persistence Image).
* **`run_batch_tda.py`** — Batch runner that processes all `.pdbqt` poses and exports `tda_features_6A.csv` / `tda_features_8A.csv` for Part 3.

See [`TDA/README.md`](TDA/README.md) for usage commands and details.

---

## Part 3: Machine Learning & Evaluation

<!-- TODO (Person 3): Fill in scaffold splitting strategy, size-bias baselines, XGBoost rescoring ablations, and TreeSHAP findings. -->

* **Validation & Baselines:** *TODO*
* **Models & Ablations:** *TODO*
* **Key Results & Interpretability:** *TODO*