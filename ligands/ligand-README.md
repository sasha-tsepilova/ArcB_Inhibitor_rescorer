# AcrB Efflux Pump Inhibitor Dataset Preparation — Pipeline Documentation

This document details the workflow, filtering rules, cheminformatics transformations, and software tools used in the executed Jupyter Notebook to construct a docking-ready ligand dataset (`handoff_to_person1/`) from a ChEMBL bioactivity export (`activity.tsv`).

---

## 1. Execution Summary & Dataset Outputs

Running the notebook processed **1,469 raw bioactivity records** from `activity.tsv` and produced **128 ready-to-dock 3D ligands** with zero conformer or serialization failures:

| Output Artifact | Location | Description | Count / Details |
| :--- | :--- | :--- | :--- |
| **3D Ligand Structures** | `handoff_to_person1/ligands_pdbqt/*.pdbqt` | AutoDock Vina-ready `.pdbqt` files (`ACT_001`–`ACT_050`, `DEC_001`–`DEC_078`) | **128 files** (0 failed) |
| **Active Ligands Table** | `handoff_to_person1/actives.csv` | Standardized active inhibitors (`label = 1`) with SMILES, Murcko scaffolds, MW, and LogP | **50 compounds** (selected from 817 active rows) |
| **Decoy Ligands Table** | `handoff_to_person1/decoys.csv` | Property-matched negative controls (`label = 0`) with SMILES, Murcko scaffolds, MW, and LogP | **78 compounds** (20 true TSV inactives + 58 RDKit-generated decoys) |
| **Master Index** | `handoff_to_person1/dataset_master.csv` | Combined dataset (`actives` + `decoys`) including ChEMBL IDs and `source_metric` provenance | **128 compounds** |

---

## 2. Software Stack & Tools Used

| Tool / Library | Specific Modules / Functions Used | Role in the Pipeline |
| :--- | :--- | :--- |
| **Python Standard Library** | `os` | Directory creation (`os.makedirs`) and cross-platform file path handling (`os.path.join`). |
| **NumPy** | `numpy` (`np.inf`) | Numeric infinity sentinel values for ranking inactive records during potency sorting. |
| **pandas** | `read_csv`, `DataFrame`, `to_numeric`, `apply`, `sort_values`, `concat`, `to_csv` | Tabular ingestion, delimiter detection, metadata/potency filtering, sorting, and CSV export. |
| **RDKit** | `Chem`, `RDLogger`, `Descriptors`, `SaltRemover`, `AllChem`, `rdChemReactions`, `MurckoScaffold`, `BulkTanimotoSimilarity` | Salt stripping, fragment selection, SMILES canonicalization, physicochemical descriptors (`MolWt`, `MolLogP`), Bemis–Murcko scaffold extraction, 2048-bit Morgan fingerprints, Tanimoto similarity filtering, combinatorial amide synthesis (SMARTS), 3D conformer embedding (`ETKDGv3`), and force-field minimization (`MMFF94` / `UFF`). |
| **Meeko** | `MoleculePreparation`, `PDBQTWriterLegacy.write_string` | Assignment of AutoDock atom types, partial charges, and rotatable bond torsion trees, followed by serialization into `.pdbqt` files. |

---

## 3. Step-by-Step Breakdown of What Was Done

### Step 0: Ingestion & Environment Setup (Cell 1)
* **Log Suppression:** Disabled verbose RDKit C++ console warnings via `RDLogger.DisableLog('rdApp.*')`.
* **Directory Initialization:** Created `handoff_to_person1/ligands_pdbqt/` to store output structures and metadata tables.
* **Delimiter Auto-Detection & Loading:** Inspected the first line of `activity.tsv` to detect tab (`\t`) vs. semicolon (`;`) separation and loaded **1,469 rows** into a `pandas.DataFrame`.

---

### Step 1: Active Compound Filtering, Potency Ranking & Standardization (Cell 2)
Starting from 1,469 raw rows, the notebook applied sequential biological and chemical filters:

1. **Organism & Target Confidence Filtering:**
   * Kept rows where `Target Organism` matched `"Escherichia coli"` (case-insensitive) when present.
   * Kept rows with `Target Confidence Score >= 7` when present.
2. **Data Integrity Cleanup:**
   * Dropped rows missing `Smiles` (or `Canonical Smiles`) or `Standard Value`, and coerced `Standard Value` to numeric values.
3. **Standalone Reference Antibiotic Exclusion:**
   * Removed rows whose `Molecule Name` contained known control antibiotics tested as substrates in efflux synergy assays (`ciprofloxacin`, `levofloxacin`, `tetracycline`, `chloramphenicol`, `erythromycin`, `doxorubicin`, `minocycline`, `novobiocin`, `oxacillin`).
4. **Endpoint-Specific Potency Classification & Ranking (`evaluate_activity`):**
   * Excluded right-censored inactive bounds (`>` in `Standard Relation`) on concentration endpoints (`MIC`, `EC90`, `Kd`).
   * Classified rows as active (`is_active = True`) and assigned a continuous `potency_rank_score` (lower score = stronger potency) using the following criteria:
     * **`MIC`, `EC90`, or `Kd`:** Active if `Standard Units == "nM"` and `Standard Value <= 10000` ($\le 10\,\mu	ext{M}$, ranked by $\mu	ext{M}$ value), OR if `Standard Units` is `"ug.mL-1"` / `"ug/mL"` and `Standard Value <= 16` (ranked directly by value).
     * **`Inhibition`:** Active if `"<"` is not in `Standard Relation` and `Standard Value >= 50` ($\ge 50\%$ efflux inhibition, ranked by `100.0 - val`).
     * **`FC` (Fold Change):** Active if `"<"` is not in `Standard Relation` and `Standard Value >= 4` ($\ge 4$-fold MIC reduction, ranked by `1.0 / val`).
   * Out of 1,469 rows, **817 rows** passed these activity thresholds and were sorted in ascending order of `potency_rank_score` so the strongest inhibitors (e.g., `100%` inhibition, `MIC = 0.0019 ug/mL`, `FC = 128`) were prioritized first.
5. **RDKit Chemical Standardization (`standardize_mol`):**
   * Parsed SMILES into RDKit `Mol` objects (`Chem.MolFromSmiles`).
   * Stripped counterions/salts using `SaltRemover.SaltRemover().StripMol(..., dontRemoveEverything=True)`.
   * Split disconnected components via `Chem.GetMolFrags` and retained only the largest covalent fragment by heavy atom count.
   * Enforced a molecular weight window of $150 \le 	ext{MW} \le 800	ext{ Da}$ (`Descriptors.MolWt`).
   * Canonicalized isomeric SMILES (`Chem.MolToSmiles(mol, isomericSmiles=True)`).
6. **Deduplication & Top-50 Selection:**
   * Iterated through the potency-sorted active pool, deduplicating by canonical SMILES and extracting Bemis–Murcko scaffolds (`MurckoScaffold.MurckoScaffoldSmiles`), `MW`, and `LogP` (`Descriptors.MolLogP`).
   * Capped collection at the **top 50 unique standardized actives** (`ACT_001` through `ACT_050`).

---

### Step 2: Property-Matched Decoy Generation (Cell 3)
To build a negative control set (`label = 0`) without physicochemical bias or structural leakage from active analogs:

1. **Active Distribution Profiling:**
   * Computed the mean and standard deviation of `MW` (floor $\sigma \ge 35.0	ext{ Da}$) and `LogP` (floor $\sigma \ge 0.8$) across the 50 curated actives.
   * Computed 2048-bit radius-2 Morgan fingerprints (`AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)`) for all 50 actives.
2. **Candidate Decoy Filtering (`try_add_decoy`):**
   * Standardized every candidate through `standardize_mol` and rejected any SMILES already present in the active or decoy sets.
   * **Physicochemical Matching:** Required candidate `MW` to lie within $\mu_{	ext{MW}} \pm 1.5\sigma_{	ext{MW}}$ and `LogP` within $\mu_{	ext{LogP}} \pm 1.5\sigma_{	ext{LogP}}$.
   * **Topological Dissimilarity:** Calculated bulk Tanimoto similarity (`BulkTanimotoSimilarity`) against all 50 active fingerprints and rejected candidates with maximum similarity $\ge 0.35$.
3. **Two-Stage Decoy Sourcing:**
   * **Stage 1 (Experimental Inactives from TSV):** Scanned all rows in `activity.tsv` where `is_active == False`. This yielded **20 property-matched true inactives** (`TSV_INACTIVE` / ChEMBL IDs).
   * **Stage 2 (Combinatorial & Drug-Like Supplementation):** Supplemented the pool with 24 curated drug-like scaffolds plus a virtual combinatorial amide library synthesized in RDKit via SMARTS reaction (`[C:1](=[O:2])[OH].[N;H2,H1:3]>>[C:1](=[O:2])[N:3]`) across 12 carboxylic acids and 15 amines ($12 	imes 15 = 180$ products). Applying the same $\pm 1.5\sigma$ property-matching and Tanimoto $< 0.35$ filters added **58 synthetic matched decoys**, bringing the final decoy count to **78 decoys** (`DEC_001` through `DEC_078`).

---

### Step 3: 3D Conformer Embedding, Energy Minimization & `.pdbqt` Export (Cell 4)
All **128 molecules** (50 actives + 78 decoys) were converted from 2D SMILES into 3D docking-ready structures:

1. **Hydrogen Addition:** Explicit hydrogens were added to each RDKit molecule (`Chem.AddHs(mol)`).
2. **3D Coordinate Generation (`ETKDGv3`):**
   * Embedded 3D conformers using distance geometry with torsion angle preferences (`AllChem.ETKDGv3()`, `randomSeed = 42`), with a fallback to random-coordinate embedding (`useRandomCoords=True`) if standard embedding failed.
3. **Force-Field Geometry Optimization:**
   * Minimized conformer energy using the Merck Molecular Force Field (`AllChem.MMFFOptimizeMolecule(mol, maxIters=500)`), with an automatic fallback to the Universal Force Field (`AllChem.UFFOptimizeMolecule`) if MMFF94 parameters were unavailable.
4. **AutoDock Vina Preparation (`Meeko`):**
   * Initialized `MoleculePreparation()` and processed each 3D molecule (`preparator.prepare(mol)`) to assign AutoDock atom types, Gasteiger partial charges, and rotatable bond torsion trees.
   * Serialized the prepared setup into `.pdbqt` format via `PDBQTWriterLegacy.write_string(setup)` and saved each file to `handoff_to_person1/ligands_pdbqt/<ligand_id>.pdbqt`.
   * **Result:** All **128 / 128** ligands succeeded (`0` failures).
5. **Handoff CSV Export:**
   * Exported `actives.csv` (50 rows), `decoys.csv` (78 rows), and `dataset_master.csv` (128 rows) into `handoff_to_person1/`, ensuring a 1-to-1 correspondence between CSV entries and `.pdbqt` structure files.