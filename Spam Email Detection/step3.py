# Step 3: Text Representation (TF-IDF Vectorization)

import pandas as pd
from sklearn.model_selection import StratifiedKFold # pyright: ignore[reportMissingModuleSource]
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Copy the first half of step2:
dc = pd.read_csv('Spam Email Detection/clean_data.csv')
x = dc['text']# seperate the data into two: features (x) and expected value (y)
y = dc['label'].map({'ham': 0, 'spam': 1}).astype(int)
strat_k = StratifiedKFold(n_splits = 5,shuffle= True, random_state = 42)# make the stratified k-fold splitter

# make our TF-IDF vectorizer with hyperparameters:
tf_idf = TfidfVectorizer(ngram_range=(1,2), # catches single words and 2-word phrases
                         min_df=2,      # ignores typos or strings that're in only 1 training email
                         max_df=0.95,   # ignore filler words that're in 95% of the emails
                         sublinear_tf=True # applie log term-freq scaling
                         )

# try fold transformation w/ no leaks & verify the dimensions:
for fold, (train_i, val_i) in enumerate(strat_k.split(x,y), start=1):
    train_tfidf = tf_idf.fit_transform(x.iloc[train_i])
    val_tfidf = tf_idf.transform(x.iloc[val_i])

    #test each fold:
    feature_names = tf_idf.get_feature_names_out()
    top_idf_idx = np.argsort(tf_idf.idf_)[::-1][:10]
    print(f"Fold {fold} | Vocab size |V|: {len(feature_names)}")
    print(f" both train and val matrices have the same vocab size: {train_tfidf.shape[1] == val_tfidf.shape[1]}")
    print(f" sparsity: {train_tfidf.nnz / (train_tfidf.shape[0] * train_tfidf.shape[1]):.6f}")
    print(f" top IDF features: \n {feature_names[top_idf_idx]}")


'''
to run, use command in terminal:

.venv/bin/python "Spam Email Detection/step3.py"

'''
