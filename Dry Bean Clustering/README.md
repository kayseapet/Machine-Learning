
# Project 2: Unsupervised Learning with Dry Bean Data

## Overview
This project investigates natural morphological groupings in the Dry Bean dataset ($N = 13,611$ samples, $16$ numerical geometric measurements) without using target class labels during training or preprocessing. We compare K-Means and Agglomerative Hierarchical Clustering (Ward linkage) at $K = 7$ clusters across both standardized 16-dimensional feature space and PCA-reduced 4-dimensional space, evaluating internal cluster separation via Silhouette Scores and interpreting the resulting physical bean profiles.

## Dependencies and Versions
Python 3.11+ is required. Exact package versions are pinned in `requirements.txt` (generated via `pip freeze`, core libraries: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `openpyxl`).

To recreate the environment:
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

```

## Random Seeds & Reproducibility

All stochastic steps (`PCA` and `KMeans` initialization with `n_init=20`) use `random_state=42`. Agglomerative Hierarchical Clustering (`linkage="ward"`) is deterministic.

## Execution Instructions & Runtime

Run the complete pipeline from inside the `Dry Bean Clustering/` directory:

```bash
bash run_all.sh

```

Total runtime is approximately 10–15 seconds on a standard CPU (requires ~1.5 GB RAM for Agglomerative pairwise distance matrix construction across $13,611$ samples).

---


## Directory Structure
```text
Dry Bean Clustering/
├── Peters_DryBeanClusters.csv
├── README.md
├── requirements.txt
├── run_all.sh
├── Original data/
│   ├── Dry_Bean_Dataset.txt
│   └── Dry_Bean_Dataset.xlsx
├── results/
│   ├── agg_ward_pca_2d.png
│   ├── clean_beans.csv
│   ├── cluster_assignments.csv
│   ├── kmeans_pca_2d.png
│   ├── step1_output.txt
│   ├── step2_output.txt
│   ├── step3_output.txt
│   └── step4_output.txt
└── scripts/
    ├── step1.py
    ├── step2.py
    ├── step3.py
    └── step4.py
```

## Project Roadmap

- [x] **Step 1: Data Inspection & Leakage Prevention (`scripts/step1.py`)**
  - [x] Load `Original data/Dry_Bean_Dataset.xlsx` ($N = 13,611$ samples, $16$ numerical features).
  - [x] Assign 1-based `sample_id` (`1` to `13611`) to preserve exact original row order.
  - [x] Isolate and drop the target `Class` column to prevent label leakage.
  - [x] Audit missing values (`0` found), exact duplicate rows (`68` found and retained), and upper-tail size skewness, saving `results/clean_beans.csv`.
- [x] **Step 2: Feature Standardization & Dimensionality Reduction (`scripts/step2.py`)**
  - [x] Standardize all 16 numerical features to zero mean ($\mu = 0$) and unit variance ($\sigma = 1$).
  - [x] Fit full PCA across all 16 standardized components and evaluate cumulative explained variance.
  - [x] Apply a $95\%$ cumulative variance threshold to retain $p = 4$ components ($95.02\%$ total variance).
- [x] **Step 3: Clustering Configurations & Internal Evaluation (`scripts/step3.py`)**
  - [x] Set $K = 7$ clusters for both K-Means (`n_init=20`, `random_state=42`) and Agglomerative Hierarchical Clustering (`linkage="ward"`).
  - [x] Run all 4 experimental configurations across 16D standardized space and 4D PCA space (`kmeans_std`, `kmeans_pca`, `agg_ward_std`, `agg_ward_pca`).
  - [x] Compute Euclidean Silhouette Scores and cluster size distributions, exporting `results/cluster_assignments.csv`.
- [x] **Step 4: Visualization, Feature Summarization & Final Export (`scripts/step4.py`)**
  - [x] Generate 2D PCA projections (`results/kmeans_pca_2d.png` and `results/agg_ward_pca_2d.png`) and document omitted variance ($13.12\%$) from $\text{PC3}$ and $\text{PC4}$.
  - [x] Map `kmeans_pca` cluster assignments back to unstandardized physical features to interpret morphological bean profiles.
  - [x] Select `kmeans_pca` (highest Silhouette Score: `0.3277`) as the final model and export `Peters_DryBeanClusters.csv` (`13,612` lines).

## Pipeline Steps & Key Results

### Step 1: Data Inspection & Cleaning (`scripts/step1.py`)
- **Process:** Loaded `Dry_Bean_Dataset.xlsx`, inserted a 1-based `sample_id` column (`1` to `13611`), dropped the target `Class` column to prevent label leakage, and audited the 16 remaining numerical features.
- **Audit Findings:** `0` missing values; `68` exact duplicate feature rows; strong right-skewness in size-related measurements (`Area` ranges from `20,420` to `254,616`, `Perimeter` from `524.74` to `1,985.37`).
- **Decision (Retain All Rows & Document):** Rather than deleting duplicate rows or winsorizing/log-transforming extreme size values, all `13,611` samples were retained intact. Because the submission requires a cluster assignment for every original `sample_id`, retaining all rows avoids post-hoc prediction steps. Furthermore, extreme upper-tail size measurements represent the naturally larger *Bombay* bean variety rather than sensor errors; compressing those values would distort Euclidean distances and merge distinct size classes.

### Step 2: Standardization & Dimensionality Reduction (`scripts/step2.py`)
- **Process:** Standardized all 16 features to zero mean ($\mu = 0$) and unit variance ($\sigma = 1$) via $z_{ij} = (x_{ij} - \mu_j) / \sigma_j$ so pixel-area features do not dominate dimensionless shape ratios (`Eccentricity`, `Roundness`, `Solidity`). Fitted full PCA across all 16 standardized components.
- **Decision (95% Cumulative Variance Threshold):** Chose a $95\%$ cumulative explained variance cutoff over subjective scree-plot inspection. Retaining $p = 4$ components captures **$95.02\%$** of total variance ($\text{PC1} = 55.47\%$, $\text{PC2} = 26.43\%$, $\text{PC3} = 8.01\%$, $\text{PC4} = 5.11\%$), removing collinear redundancy across the remaining 12 dimensions while preserving geometric signal.

### Step 3: Clustering Methods & Experimental Matrix (`scripts/step3.py`)
- **Process:** Evaluated four configurations ($2 \text{ algorithms} \times 2 \text{ feature spaces}$) with $K = 7$ clusters:
  1. `kmeans_std` (16D standardized): Silhouette Score = `0.3094` (cluster sizes: `520` to `3,157`)
  2. `kmeans_pca` (4D PCA space): Silhouette Score = **`0.3277`** (cluster sizes: `519` to `3,262`)
  3. `agg_ward_std` (16D standardized): Silhouette Score = `0.2839` (cluster sizes: `117` to `3,278`)
  4. `agg_ward_pca` (4D PCA space): Silhouette Score = `0.2977` (cluster sizes: `523` to `3,930`)
- **Decision (Agglomerative Ward Linkage as Second Method):** Paired K-Means with Agglomerative Hierarchical Clustering (`linkage="ward"`) because it directly accepts `n_clusters=7`, assigns every sample without leaving `-1` noise labels (unlike DBSCAN), and is fully deterministic.
- **Decision (PCA Impact):** Reducing dimensionality from 16D to 4D improved Silhouette Scores for both K-Means (`+0.0183`) and Ward Agglomerative (`+0.0138`), and prevented Ward clustering from fracturing off an overly small `117`-sample cluster.

### Step 4: Visualization, Interpretation & Final Selection (`scripts/step4.py`)
- **Decision (Final Configuration — `kmeans_pca`):** Selected `kmeans_pca` for final export because it achieved the highest Silhouette Score (`0.3277`), cleanly isolated the ~521-sample giant bean variety (`Cluster 4`), and maintained balanced partition sizes across the remaining six varieties.
- **PCA Visualization vs. Clustering Distinction:** Generated 2D scatter plots projected onto $\text{PC1}$ ($55.47\%$ variance) and $\text{PC2}$ ($26.43\%$ variance), capturing $81.90\%$ total variance. Apparent visual overlap between `Cluster 0` (irregular/indented boundaries, lowest `Solidity = 0.9727`) and `Cluster 6` (slender/elongated beans, highest `AspectRation = 2.0391`) in 2D occurs because K-Means separated those groups along $\text{PC3}$ ($8.01\%$) and $\text{PC4}$ ($5.11\%$), which are flattened in a 2D projection.

#### 2D PCA Cluster Projections
**K-Means ($K=7$) on 4D PCA Space:**
![K-Means 2D PCA Projection](results/kmeans_pca_2d.png)

**Agglomerative Ward ($K=7$) on 4D PCA Space:**
![Agglomerative Ward 2D PCA Projection](results/agg_ward_pca_2d.png)


- **Final Export:** Mapped `kmeans_pca` labels back to original unstandardized units for physical interpretation and exported `Peters_DryBeanClusters.csv` (`13,612` lines: header `sample_id,Class_id` plus `13,611` integer assignments).


