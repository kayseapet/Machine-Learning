# Project 1: Spam Email Detection

Build a supervised machine learning classification system in Python to distinguish between **Spam** (`1`) and **Ham** (`0`) emails, evaluate candidate models using stratified cross-validation, and generate predictions for an unlabeled test set.

---

## Environment & Reproducibility

> **Compliance Note:** Built exclusively using standard Python machine learning libraries (`pandas`, `numpy`, `scikit-learn`) on the provided training datasets. No external labeled datasets or pretrained language models are used.

* **Python Version:** 3.11 (isolated virtual environment `.venv`)
* **Dependencies:** Pinned in `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib`, `threadpoolctl`)
* **Controlled Randomness:** Fixed seed `random_state=42` applied to `StratifiedKFold` (Steps 2–3) and all stochastic classifiers/solvers (Step 4).
* **Execution Instructions:**
  ```bash
  # Step 1: Schema alignment, text normalization, and deduplication -> outputs clean_data.csv
  .venv/bin/python "Spam Email Detection/step1.py"

  # Step 2: Target encoding (ham=0, spam=1) and 5-fold stratified split verification
  .venv/bin/python "Spam Email Detection/step2.py"

  # Step 3: Leak-free TF-IDF vectorization verification across stratified folds
  .venv/bin/python "Spam Email Detection/step3.py"

  ```

* **Expected Outputs (Current):** `Spam Email Detection/clean_data.csv` (4,177 deduplicated, non-empty records: 3,275 Ham, 902 Spam) and verified 5-fold stratified TF-IDF vocabulary alignment.

---

## Project Roadmap

- [x] **Step 1:** Data Cleaning, Schema Alignment & Deduplication
- [x] **Step 2:** Stratified Validation Split & Leakage Prevention
- [x] **Step 3:** Text Representation (TF-IDF Vectorization)
- [ ] **Step 4:** Model Selection & Hyperparameter Comparison
- [ ] **Step 5:** Evaluation Metrics & Error Analysis
- [ ] **Step 6:** Final Retraining & Test Set Prediction (`LastName_Spam.txt`)



---

## Dataset Overview

* **Training Dataset 1 (`spam_train1.csv`):** 2,228 records (1,927 Ham, 301 Spam)
* **Training Dataset 2 (`spam_train2.csv`):** 2,068 records (1,440 Ham, 628 Spam)
* **Combined Raw Total:** 4,296 records (3,367 Ham, 929 Spam)
* **Test Dataset (`spam_test.csv`):** 6,447 unlabeled records

---

## Step 1: Data Cleaning & Deduplication (`step1.py`)

### 1. Schema Alignment & Merging

* **Issue Identified:** `spam_train1.csv` stores labels in `v1` and text in `v2` (alongside empty/artifact columns `Unnamed: 2`–`4`), whereas `spam_train2.csv` uses `label`, `text`, `label_num`, and an index artifact `Unnamed: 0`.
* **Resolution:** Isolated the target and text columns in both datasets, renamed `v1` -> `label` and `v2` -> `text` in Dataset 1, and concatenated both tables vertically (`pd.concat(..., ignore_index=True)`).
* **Verification:** Confirmed row count preservation ($2,228 + 2,068 = 4,296$) and verified alignment of the first and last 5 rows against the source files.

### 2. Stateless Text Normalization

Applied deterministic string cleaning across all records prior to duplicate detection:

* **Lowercasing:** Standardized all characters to lowercase to prevent vocabulary inflation during TF-IDF vectorization.
* **Header Stripping:** Removed the leading `subject:` prefix present exclusively in Dataset 2 (`r'^subject:\s*'`) so the token `"subject"` does not act as a spurious dataset-source predictor, while retaining the informative words within the subject line itself.
* **Whitespace Normalization:** Collapsed consecutive whitespace, newlines (`\r`, `\n`), and tabs into single spaces (`r'\s+'` -> `' '`) and stripped leading/trailing whitespace. Discourse markers such as `"re:"` and `"fw:"` were preserved as informative n-gram features.

### 3. Deduplication, Edge-Case Patch & Conflict Resolution

* **Exact Duplicates:** Removed identical `(text, label)` pairs (`keep='first'`) so identical emails cannot appear in both training and validation folds (preventing data leakage).
* **Conflicting Labels:** Checked for normalized text entries associated with both `ham` and `spam` labels (`keep=False`) to eliminate contradictory training targets (0 conflicts found).
* **Post-Normalization Empty String Patch:** During Step 3 vectorization, `TfidfVectorizer` raised a `ValueError` due to an `np.nan` document. Tracing the lineage revealed that stripping `subject:` and whitespace reduced one header-only record to an empty string `""`, which `pd.read_csv()` later parsed as `NaN`. `step1.py` was patched to filter out empty strings (`merged_ds[merged_ds['text'] != '']`) prior to exporting `clean_data.csv`.
* **Post-Cleaning Dataset Summary:**
* Exact duplicates removed: `111`
* Conflicting label rows removed: `0`
* Empty post-normalization rows removed: `1`
* Final clean dataset shape: `4,177` rows x 2 columns
* Final class distribution: `3,275` Ham (78.41%), `902` Spam (21.59%)



---

## Step 2: Validation Split Strategy (`step2.py`)

### 1. Target Encoding & Splitter Configuration

* **Target Encoding:** Mapped string labels to binary integers (`'ham'` -> `0`, `'spam'` -> `1`) as `int64` to match the dataset's numeric convention and establish `1` (Spam) as the positive class.
* **Stratified Cross-Validation:** Configured `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` to partition the 4,177 clean records into 5 disjoint folds (~80% train / ~20% validation per round) while preserving the overall ~21.59% spam proportion across every split.

### 2. Verification Results

Confirmed zero index overlap ($I_{\text{train}}^{(k)} \cap I_{\text{val}}^{(k)} = \emptyset$), complete row coverage ($|I_{\text{train}}^{(k)}| + |I_{\text{val}}^{(k)}| = 4,177$), and balanced spam ratios across all 5 folds:

* **Fold 1:** Train = 3,341 | Val = 836
* **Fold 2:** Train = 3,341 | Val = 836
* **Fold 3:** Train = 3,342 | Val = 835
* **Fold 4:** Train = 3,342 | Val = 835
* **Fold 5:** Train = 3,342 | Val = 835

---

## Step 3: Text Representation (`step3.py`)

### 1. TF-IDF Vectorization & Leakage Prevention

* **Why No Vectorized CSV Is Saved:** Inverse Document Frequency ($\text{IDF}$) computes global document counts across a corpus. Fitting `TfidfVectorizer` on all 4,177 rows prior to splitting would leak validation fold statistics into training features. Instead, `TfidfVectorizer` is fitted strictly on $D_{\text{train}}^{(k)}$ inside each fold and applied via `.transform()` to $D_{\text{val}}^{(k)}$.
* **Hyperparameters Configured:**
* `ngram_range=(1, 2)`: Captures both unigrams (single words) and bigrams (two-word phrases).
* `min_df=2`: Filters out single-occurrence typos and rare noise tokens.
* `max_df=0.95`: Excludes corpus-wide filler terms appearing in >95% of documents.
* `sublinear_tf=True`: Applies logarithmic term-frequency scaling ($1 + \ln(\text{tf})$) so repeated words in long emails do not dominate short SMS messages.



### 2. Fold Verification Summary

Confirmed exact vocabulary alignment (`train_tfidf.shape[1] == val_tfidf.shape[1] == True`) and high matrix sparsity (~99.78% zeros) across all 5 folds:

* **Fold 1:** Vocabulary $|V^{(1)}| = 39,412$ | Sparsity = `0.002183`
* **Fold 2:** Vocabulary $|V^{(2)}| = 38,846$ | Sparsity = `0.002178`
* **Fold 3:** Vocabulary $|V^{(3)}| = 40,190$ | Sparsity = `0.002162`
* **Fold 4:** Vocabulary $|V^{(4)}| = 37,367$ | Sparsity = `0.002200`
* **Fold 5:** Vocabulary $|V^{(5)}| = 40,094$ | Sparsity = `0.002162`

---

## Step 4: Model Selection & Comparison

*(Pending)*

## Step 5: Evaluation & Error Analysis

*(Pending)*

## Step 6: Final Predictions & Expected Outputs

*(Pending — final output file: `LastName_Spam.txt`)*

```

---

### Next Step: Moving into Steps 4 & 5

Once you paste this into `Spam Email Detection/README.md`, we are ready to build `step4_5.py` to train, tune, and evaluate your three candidate models (`MultinomialNB`, `LogisticRegression`, and `LinearSVC`) inside leak-free `scikit-learn` `Pipeline` objects[cite: 67, 266]. Confirm if those three classifiers are what you want to compare, and we will write out the evaluation framework and code.

```