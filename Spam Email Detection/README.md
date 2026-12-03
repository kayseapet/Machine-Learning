# Project 1: Spam Email Detection

Build a supervised machine learning classification system in Python to distinguish between **Spam** (`1`) and **Ham** (`0`) emails, evaluate candidate models using stratified validation, and generate predictions for an unlabeled test set.

---
## Environment & Reproducibility

> **Compliance Note:** Built exclusively using standard Python machine learning libraries (`pandas`, `numpy`, `scikit-learn`) on the provided training datasets. No external labeled datasets or pretrained language models are used.

* **Python Version:** 3.11 (isolated virtual environment `.venv`)
* **Dependencies:** `pandas`, `numpy`, `scikit-learn` *(see `requirements.txt` generated via `.venv/bin/python -m pip freeze > requirements.txt`)*
* **Controlled Randomness:** Fixed seed `random_state=42` applied to `StratifiedKFold` (Step 2) and all stochastic classifiers/solvers (Step 4).
* **Execution Instructions:**
  ```bash
  # Step 1: Schema alignment, text normalization, and deduplication -> outputs clean_data.csv
  .venv/bin/python "Spam Email Detection/step1.py"

  # Step 2: Target encoding (ham=0, spam=1) and 5-fold stratified split verification
  .venv/bin/python "Spam Email Detection/step2.py"
  ```
---

## Project Roadmap

* [x] **Step 1:** Data Cleaning, Schema Alignment & Deduplication
* [ ] **Step 2:** Stratified Validation Split & Leakage Prevention
* [ ] **Step 3:** Text Representation (TF-IDF Vectorization)
* [ ] **Step 4:** Model Selection & Hyperparameter Comparison
* [ ] **Step 5:** Evaluation Metrics & Error Analysis
* [ ] **Step 6:** Final Retraining & Test Set Prediction (`LastName_Spam.txt`)

---

## Dataset Overview

* **Training Dataset 1 (`spam_train1.csv`):** 2,228 records (1,927 Ham, 301 Spam)
* **Training Dataset 2 (`spam_train2.csv`):** 2,068 records (1,440 Ham, 628 Spam)
* **Combined Raw Total:** 4,296 records (3,367 Ham, 929 Spam)
* **Test Dataset:** 6,447 unlabeled records

---

## Step 1: Data Cleaning & Deduplication

### 1. Schema Alignment & Merging

* **Issue Identified:** `spam_train1.csv` stores labels in `v1` and text in `v2` (alongside empty/artifact columns `Unnamed: 2`–`4`), whereas `spam_train2.csv` uses `label`, `text`, `label_num`, and an index artifact `Unnamed: 0`.
* **Resolution:** Isolated the target and text columns in both datasets, renamed `v1` -> `label` and `v2` -> `text` in Dataset 1, and concatenated both tables vertically (`pd.concat(..., ignore_index=True)`).
* **Verification:** Confirmed row count preservation (2,228 + 2,068 = 4,296) and verified alignment of the first and last 5 rows against the source files.

### 2. Stateless Text Normalization

Applied deterministic string cleaning across all records prior to duplicate detection:

* **Lowercasing:** Standardized all characters to lowercase to prevent vocabulary inflation during TF-IDF vectorization.
* **Header Stripping:** Removed the leading `subject:` prefix present exclusively in Dataset 2 (`r'^subject:\s*'`) so the token `"subject"` does not act as a spurious dataset-source predictor, while retaining the informative words within the subject line itself.
* **Whitespace Normalization:** Collapsed consecutive whitespace, newlines (`\r`, `\n`), and tabs into single spaces (`r'\s+'` -> `' '`) and stripped leading/trailing whitespace.

### 3. Deduplication & Conflict Resolution

* **Exact Duplicates:** Removed identical `(text, label)` pairs (`keep='first'`) so identical emails cannot appear in both training and validation folds (preventing data leakage).
* **Conflicting Labels:** Removed any normalized text entries associated with both `ham` and `spam` labels (`keep=False`) to eliminate contradictory training targets.
* **Post-Cleaning Dataset Summary:**
* Exact duplicates removed: `118`
* Conflicting label rows removed: `0`
* Final clean dataset shape: `4178` rows x 2 columns
* Final class distribution: `3275` Ham, `903` Spam



---

## Step 2: Validation Split Strategy

*(Pending)*

## Step 3: Text Representation (Vectorization)

*(Pending)*

## Step 4: Model Selection & Comparison

*(Pending)*

## Step 5: Evaluation & Error Analysis

*(Pending)*

## Step 6: Final Predictions & Expected Outputs

*(Pending — final output file: `LastName_Spam.txt`)*

```

```