# Project 1: Spam Email Detection

A reproducible supervised machine learning pipeline in Python that classifies emails and SMS messages as **Spam** (`1`) or **Ham** (`0`), evaluates multiple classifiers using 5-fold stratified cross-validation, and generates test set predictions (`Peters_Spam.txt`).

---

## Environment & Reproducibility

> **Compliance Note:** Built exclusively using standard Python machine learning libraries (`pandas`, `numpy`, `scikit-learn`) on the provided training datasets. No external labeled datasets or pretrained language models are used.

* **Python Version:** 3.11 (isolated virtual environment `.venv`)
* **Dependencies:** Pinned in `requirements.txt` (`pandas`, `numpy`, `scikit-learn`)
* **Controlled Randomness:** Fixed seed `random_state=42` applied across `StratifiedKFold` (Steps 2–5) and linear model solvers (Steps 4–6).
* **One-Command Pipeline Execution:**
  Run the entire 6-stage pipeline from scratch and verify all outputs automatically:
  ```bash
  bash "Spam Email Detection/run_all.sh"
  ```

*(Or run individual scripts sequentially from the `Spam Email Detection/` directory via `python3 scripts/step1.py` through `python3 scripts/step6.py`).*

---

## Repository Structure

```text
Spam Email Detection/
├── Original Training Datasets/
│   ├── spam_train1.csv         # Raw Dataset 1 (2,228 SMS-style records)
│   ├── spam_train2.csv         # Raw Dataset 2 (2,068 corporate email records)
│   └── spam_test.csv           # Unlabeled evaluation dataset (6,447 records)
├── scripts/
│   ├── step1.py                # Schema alignment, text normalization, empty-row filtering, deduplication
│   ├── step2.py                # Binary target encoding (0/1) & 5-fold stratified split verification
│   ├── step3.py                # Fold-isolated TF-IDF vectorization & sparsity/vocabulary verification
│   ├── step4.py                # Leak-free GridSearchCV comparison across 3 classifier families
│   ├── step5.py                # Out-of-fold confusion matrix & False Positive / False Negative extraction
│   └── step6.py                # Full-corpus retraining & test inference -> Peters_Spam.txt
├── results/
│   ├── clean_data.csv          # Deduplicated training corpus (4,177 records)
│   ├── step1_output.txt        # Row-accounting & deduplication audit log
│   ├── step2_output.txt        # Fold balance & disjointness verification log
│   ├── step3_output.txt        # Vocabulary size & matrix sparsity verification log
│   ├── step4_output.txt        # Cross-validation model comparison summary
│   ├── step5_output.txt        # Out-of-fold confusion matrix & sample error log
│   └── step6_output.txt        # Test prediction verification & class distribution log
├── Peters_Spam.txt             # Final test predictions (6,447 binary labels, 1 per line)
├── run_all.sh                  # Automated end-to-end reproducibility runner
├── requirements.txt            # Pinned Python package versions
└── README.md                   # Project documentation
```

---

## Project Roadmap

* [x] **Step 1:** Data Cleaning, Schema Alignment & Deduplication (`scripts/step1.py`)
* [x] **Step 2:** Stratified Validation Split & Leakage Prevention (`scripts/step2.py`)
* [x] **Step 3:** Text Representation via TF-IDF Vectorization (`scripts/step3.py`)
* [x] **Step 4:** Model Selection & Hyperparameter Comparison (`scripts/step4.py`)
* [x] **Step 5:** Evaluation Metrics & Qualitative Error Analysis (`scripts/step5.py`)
* [x] **Step 6:** Final Retraining & Test Set Prediction (`scripts/step6.py` -> `Peters_Spam.txt`)

---

## Pipeline Summary & Key Results

### Step 1: Data Integration, Normalization & Deduplication (`scripts/step1.py`)

* **Raw Datasets:** Concatenated `spam_train1.csv` (2,228 records: 1,927 Ham, 301 Spam) and `spam_train2.csv` (2,068 records: 1,440 Ham, 628 Spam) into 4,296 unified `(label, text)` records.
* **Stateless Normalization:** Applied lowercase folding, Dataset 2 header prefix removal (`r'^subject:\s*'`), and whitespace collapsing (`r'\s+'` -> `' '`).
* **Empty-Row & Duplicate Removal:** Removed 8 records that became empty strings post-normalization (preventing downstream `NaN` parsing errors in `TfidfVectorizer`), 111 exact `(text, label)` duplicates, and 0 conflicting-label duplicates.
* **Final Clean Corpus (`results/clean_data.csv`):** **4,177 unique records** (3,275 Ham [78.41%], 902 Spam [21.59%]).

### Step 2: Validation Split Strategy (`scripts/step2.py`)

* Encoded labels deterministically (`ham` -> `0`, `spam` -> `1`) and verified `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
* Confirmed zero index overlap, 100% row coverage (3,341–3,342 train / 835–836 validation per fold), and consistent validation spam rates (21.56%–21.65%).

### Step 3: Text Representation (`scripts/step3.py`)

* Verified leak-free fold-level `TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)` transformations.
* Confirmed aligned feature dimensions between train and validation folds (`|V|` ranging from 37,367 to 40,190 features; ~99.78% matrix sparsity).

### Step 4: Model Selection & 5-Fold Cross-Validation (`scripts/step4.py`)

Evaluated three distinct classifier families inside leak-free `scikit-learn` `Pipeline` objects (`mean ± std` across 5 folds):

| Model | Best Params | Accuracy | Macro-F1 | Spam Precision | Spam Recall | Spam F1 | Ham FPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Multinomial NB (Baseline)** | `alpha=0.1` | 0.9591 ± 0.0049 | 0.9372 ± 0.0083 | 0.9496 ± 0.0074 | 0.8558 ± 0.0245 | 0.9001 ± 0.0135 | 0.0125 ± 0.0020 |
| **Logistic Regression** | `C=10.0` | 0.9543 ± 0.0123 | 0.9279 ± 0.0217 | 0.9646 ± 0.0034 | 0.8181 ± 0.0578 | 0.8842 ± 0.0361 | 0.0082 ± 0.0007 |
| **Linear SVM (`LinearSVC`)** | `C=5.0` | **0.9603 ± 0.0105** | **0.9384 ± 0.0179** | 0.9579 ± 0.0072 | 0.8536 ± 0.0519 | **0.9018 ± 0.0295** | 0.0104 ± 0.0020 |

* **Selected Winner:** `LinearSVC(C=5.0)` achieved the highest Accuracy (96.03%), Macro-F1 (0.9384), and Spam F1 (0.9018) with a 1.04% Ham False Positive Rate.

### Step 5: Confusion Matrix & Error Analysis (`scripts/step5.py`)

* **Out-of-Fold Confusion Matrix (`LinearSVC`, `C=5.0`):** `TN = 3,241`, `FP = 34`, `FN = 132`, `TP = 770`.
* **Key Error Patterns:** False positives occurred primarily on short SMS messages containing URLs or account-request phrasing; false negatives occurred on obfuscated leetspeak (`0a$networks`, `4msgs`), Unicode-corrupted currency symbols (`å£250`), and conversational charity/lure scams.

### Step 6: Final Test Inference (`scripts/step6.py` -> `Peters_Spam.txt`)

* Retrained `TfidfVectorizer` + `LinearSVC(C=5.0)` on 100% of `results/clean_data.csv` (4,177 records) and predicted labels for all 6,447 records in `spam_test.csv`.
* **Predicted Test Breakdown:** 5,265 Ham (81.67%) and 1,182 Spam (18.33%).
