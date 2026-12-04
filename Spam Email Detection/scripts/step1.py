# Step 1: Data Cleaning & Deduplication

import pandas as pd  # pyright: ignore[reportMissingModuleSource]

# load the first dataset
ds1 = pd.read_csv('Original Training Datasets/spam_train1.csv')

# load 2nd dataset
ds2 = pd.read_csv('Original Training Datasets/spam_train2.csv')

# clean up the columns! only the two with the spam vs ham and email content
                    # v rename ds1 columns to match ds2 for easy merge
ds1 = ds1[['v1','v2']].rename(columns={'v1':'label', 'v2':'text'}) # choosing to changing ds1 instead of ds2 bc 'label' and 'text' are more accurate column names
ds2 = ds2[['label', 'text']]

# concat the two vertically (combining them)
merged_ds = pd.concat([ds1, ds2], ignore_index=True) #ignore index resets the row numbers


# check it worked:
total_rows =  ds1.shape[0] + ds2.shape[0]
print(f"correct length: {merged_ds.shape[0] == total_rows} ") # should return true
print(merged_ds.head(), "\n", ds1.head()) # should be equal (except for columns)
print(merged_ds.tail(), "\n", ds2.tail()) # should be equal (except for columns)


# start normalizing the data!! 
merged_ds["text"] = (
    merged_ds['text']
    .str.lower()    # lowercase
    .str.replace(r'^subject:\s*', '', regex=True) #remove leading 'subject'
    .str.replace(r'\s+', ' ', regex=True) #reduce extra whitespaces
    .str.strip() #strip ending
    )

# count and remove empty/null rows after normalization
before_empty_drop = len(merged_ds)
merged_ds = merged_ds.dropna(subset=['text', 'label'])
merged_ds = merged_ds[merged_ds['text'] != ''].reset_index(drop=True)
empty_removed = before_empty_drop - len(merged_ds)

# remove duplicates from the merged dataset: both exact and dupes with conflicting labels
exact_dupes = merged_ds.duplicated(subset=['text', 'label']).sum()
merged_ds = merged_ds.drop_duplicates(subset=['text', 'label'], keep='first') # keep decides which dupe to keep, in this case we'll keep the first one

conflict_dupes = merged_ds.duplicated(subset=['text'], keep=False).sum() # we wont keep any dupes if they're conflicted on whether its spam vs ham
merged_ds = merged_ds.drop_duplicates(subset=['text'], keep=False, ignore_index=True) # ignore index so it'll continue the sequential index instead of leaving gaps where rows were removed

# check it worked:
print(f"exact duplicates removed: {exact_dupes}")
print(f"conflicting label rows removed: {conflict_dupes}")
all_accounted_for = (len(merged_ds) + empty_removed + exact_dupes + conflict_dupes == total_rows)
print(f"empty rows removed: {empty_removed}")
print(f"all rows accounted for: {all_accounted_for}") # should be true
print(f"final clean dataset shape: {merged_ds.shape}")
print(merged_ds['label'].value_counts())
print(merged_ds.tail())

# export and save as a csv file
merged_ds.to_csv('results/clean_data.csv')

'''
to run, use command in terminal:

.venv/bin/python "scripts/step1.py"

'''
