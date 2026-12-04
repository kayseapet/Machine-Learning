# Step 4: Model Selection & Hyperparameter Tuning
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# load cleaned dataset and encode target (ham=0, spam=1)
dc = pd.read_csv('results/clean_data.csv')
x = dc['text'].fillna('').astype(str)
y = dc['label'].map({'ham': 0, 'spam': 1}).astype(int)

# same 5-fold stratified splitter from steps 2 & 3
strat_k = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# custom scoring dictionary (zero_division=0 prevents precision warnings on underfit C=0.1)
def ham_fpr(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return fp / (tn + fp)

scoring = {
    'accuracy': 'accuracy',
    'macro_f1': 'f1_macro',
    'spam_precision': make_scorer(precision_score, pos_label=1, zero_division=0),
    'spam_recall': make_scorer(recall_score, pos_label=1, zero_division=0),
    'spam_f1': make_scorer(f1_score, pos_label=1, zero_division=0),
    'ham_fpr': make_scorer(ham_fpr),
}

# candidate pipelines and hyperparameter grids
models = {
    'multinomial nb': (
        Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
            ('clf', MultinomialNB()),
        ]),
        {'clf__alpha': [0.1, 0.5, 1.0]},
    ),
    'logistic regression': (
        Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
            ('clf', LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        {'clf__C': [0.1, 1.0, 5.0, 10.0]},
    ),
    'linear svm (linearsvc)': (
        Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
            ('clf', LinearSVC(random_state=42)),
        ]),
        {'clf__C': [0.1, 0.5, 1.0, 5.0]},
    ),
}

# run GridSearchCV and format results grouped by model
report_lines = ["=== step 4: 5-fold stratified cross-validation results ===\n"]
best_spam_f1 = -1.0
winner_summary = ""

for name, (pipeline, param_grid) in models.items():
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        refit='spam_f1',
        cv=strat_k,
        n_jobs=-1,
    )
    grid.fit(x, y)
    idx = grid.best_index_
    cv_res = grid.cv_results_

    mean_f1 = cv_res['mean_test_spam_f1'][idx]
    if mean_f1 > best_spam_f1:
        best_spam_f1 = mean_f1
        winner_summary = f"{name} with {grid.best_params_} (spam f1 = {mean_f1:.4f})"

    print(f"model: {name}")
    print(f"  best hyperparameters : {grid.best_params_}")
    print(f"  acccuracy             : {cv_res['mean_test_accuracy'][idx]:.4f} ± {cv_res['std_test_accuracy'][idx]:.4f}")
    print(f"  macro-F1             : {cv_res['mean_test_macro_f1'][idx]:.4f} ± {cv_res['std_test_macro_f1'][idx]:.4f}")
    print(f"  spam Precision       : {cv_res['mean_test_spam_precision'][idx]:.4f} ± {cv_res['std_test_spam_precision'][idx]:.4f}")
    print(f"  spam Recall          : {cv_res['mean_test_spam_recall'][idx]:.4f} ± {cv_res['std_test_spam_recall'][idx]:.4f}")
    print(f"  spam F1-Score        : {cv_res['mean_test_spam_f1'][idx]:.4f} ± {cv_res['std_test_spam_f1'][idx]:.4f}")
    print(f"  sam False Pos. Rate  : {cv_res['mean_test_ham_fpr'][idx]:.4f} ± {cv_res['std_test_ham_fpr'][idx]:.4f}")
    print("-" * 58)

# display all the data and the best model
print(f"\nselected best model for step 5: {winner_summary}")


'''
to run, use command in terminal:

.venv/bin/python "scripts/step4.py"

'''