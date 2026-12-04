# Step 5: Final Model Evaluation, Confusion Matrix & Error Analysis
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# load cleaned dataset and encode target (ham=0, spam=1)
dc = pd.read_csv('results/clean_data.csv')
x = dc['text'].fillna('').astype(str)
y = dc['label'].map({'ham': 0, 'spam': 1}).astype(int)

# exact same 5-fold stratified splitter
strat_k = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# instantiate the winning pipeline from step 4
best_pipe = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
    ('clf', LinearSVC(C=5.0, random_state=42)),
])

# generate out-of-fold predictions across all 4,177 emails
oof_preds = cross_val_predict(best_pipe, x, y, cv=strat_k)
dc['pred'] = oof_preds

# print confusion matrix
cm = confusion_matrix(y, oof_preds)
cm_df = pd.DataFrame(
    cm,
    index=['actual ham (0)', 'actual spam (1)'],
    columns=['pred ham (0)', 'pred spam (1)'],
)
print("=== out-of-fold confusion matrix: linearsvc (c=5.0) ===")
print(cm_df)

# extract false positives and false negatives for qualitative error analysis
false_positives = dc[(y == 0) & (dc['pred'] == 1)]
false_negatives = dc[(y == 1) & (dc['pred'] == 0)]

print(f"\ntotal false positives (ham blocked as spam): {len(false_positives)}")
print("--- sample 7 false positives ---")
for idx, row in false_positives.head(7).iterrows():
    print(f"[Row {idx}] {row['text'][:200]}")

print(f"\ntotal false negatives (spam missed as ham): {len(false_negatives)}")
print("--- sample 7 false negatives ---")
for idx, row in false_negatives.head(7).iterrows():
    print(f"[row {idx}] {row['text'][:200]}")


'''
to run, use command in terminal:

.venv/bin/python "scripts/step5.py"

'''