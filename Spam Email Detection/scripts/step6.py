# Step 6: Final Model Retraining & Unlabeled Test Set Prediction
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# load 100% of the cleaned training dataset
train_df = pd.read_csv('results/clean_data.csv')
x_train = train_df['text'].fillna('').astype(str)
y_train = train_df['label'].map({'ham': 0, 'spam': 1}).astype(int)

# load the unlabeled test dataset
test_df = pd.read_csv('Original Training Datasets/spam_test.csv')

# apply the same stateless text normalization from step 1 (without dropping any rows)
def normalize_text(series):
    s = series.fillna('').astype(str)
    s = s.str.lower()
    s = s.str.replace(r'^subject:\s*', '', regex=True)
    s = s.str.replace(r'\s+', ' ', regex=True).str.strip()
    return s

text_col = 'text' if 'text' in test_df.columns else test_df.columns[-1]
x_test = normalize_text(test_df[text_col])

# fit the winning pipeline from step 4 on 100% of clean_data.csv
final_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
    ('clf', LinearSVC(C=5.0, random_state=42)),
])
final_pipeline.fit(x_train, y_train)

# predict on the test set
test_preds = final_pipeline.predict(x_test)

# checks the output is valid
row_count_matches = (len(test_preds) == len(test_df))
only_binary_labels = set(test_preds).issubset({0, 1})

print(f"prediction count matches test rows: {row_count_matches}") # should be true
print(f"predictions are strictly 0s and 1s: {only_binary_labels}") # should be true

# export predictions one per line to LastName_Spam.txt
output_filename = 'Peters_Spam.txt'  
with open(output_filename, 'w') as f:
    for pred in test_preds:
        f.write(f"{int(pred)}\n")

# check it worked
print(f"saved {len(test_preds)} predictions to {output_filename}")
print(f"predicted ham (0): {(test_preds == 0).sum()} ({(test_preds == 0).mean():.2%})")
print(f"predicted spam (1): {(test_preds == 1).sum()} ({(test_preds == 1).mean():.2%})")


'''
to run, use command in terminal:

.venv/bin/python "scripts/step6.py"

'''