# Step 2: K-Fold Cross-Validation
import pandas as pd
from sklearn.model_selection import StratifiedKFold # pyright: ignore[reportMissingModuleSource]
import numpy as np

# load our clean data
dc = pd.read_csv('Spam Email Detection/clean_data.csv')

# seperate the data into two: features (x) and expected value (y)
x = dc['text']
y = dc['label']

# make it easy: ham = 0 (normal), spam = 1 (not normal)
y = y.map({'ham': 0, 'spam': 1}).astype(int)

# check it worked, and spam proportion of all data
print(y.head()) # should print first 5 'labels' as 0s and 1s
print(f"overall spam proportion: {y.mean():.4f}")

# make the stratified k-fold splitter
strat_k = StratifiedKFold(n_splits = 5,shuffle= True, random_state = 42)

# test it worked: look at each split's has about the same spam proportion
for fold, (train_i, val_i) in enumerate(strat_k.split(x,y), start= 1):
    # check every row is used, but no row is used twice
    if len(train_i) + len(val_i) < len(dc): 
        print(f"!! Misiing rows in fold {fold}!!") #checks for full coverage
    if len(np.intersect1d(train_i,val_i)) > 0: 
        print(f"!! Overlap in fold {fold} !!") # checks for overlap

    # state's current fold's spam proportion
    train_spam_rate = y.iloc[train_i].mean()
    val_spam_rate = y.iloc[val_i].mean()
    print(f"fold {fold}: train={len(train_i)} (spam={train_spam_rate:.4f}) | "
          f"val={len(val_i)} (spam={val_spam_rate:.4f})")



'''
to run, use command in terminal:

.venv/bin/python "Spam Email Detection/step2.py"

'''