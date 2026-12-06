# Step 3: 

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

# load cleaned dataset
input_path = os.path.join("results", "clean_beans.csv")
df = pd.read_csv(input_path)
feature_cols = [col for col in df.columns if col != "sample_id"]

# standardize all 16 features and compute p=4 pca representation independently
scaler = StandardScaler()
scaled_array = scaler.fit_transform(df[feature_cols])

pca = PCA(n_components=4, random_state=42)
pca_array = pca.fit_transform(scaled_array)

# define the four experimental configurations (k=7)
configs = {
    "kmeans_std": (
        KMeans(n_clusters=7, n_init=20, random_state=42),
        scaled_array,
    ),
    "kmeans_pca": (
        KMeans(n_clusters=7, n_init=20, random_state=42),
        pca_array,
    ),
    "agg_ward_std": (
        AgglomerativeClustering(n_clusters=7, linkage="ward"),
        scaled_array,
    ),
    "agg_ward_pca": (
        AgglomerativeClustering(n_clusters=7, linkage="ward"),
        pca_array,
    ),
}

assignments_df = pd.DataFrame({"sample_id": df["sample_id"]})
summary_rows = []

print("running clustering configurations (k = 7):")
for name, (model, data_matrix) in configs.items():
    labels = model.fit_predict(data_matrix)
    assignments_df[name] = labels

    # compute silhouette score in the exact feature space used for fitting
    sil_score = silhouette_score(data_matrix, labels, metric="euclidean")

    # count cluster sizes across ids 0..6
    counts = pd.Series(labels).value_counts().reindex(range(7), fill_value=0).to_dict()
    sizes_str = ", ".join([f"c{cid}:{cnt}" for cid, cnt in counts.items()])

    print(f"\nconfig: {name}")
    print(f"silhouette score: {sil_score:.4f}")
    print(f"cluster sizes: {sizes_str}")

    summary_rows.append(
        {
            "configuration": name,
            "dimensions": data_matrix.shape[1],
            "silhouette_score": round(sil_score, 4),
            "min_cluster_size": min(counts.values()),
            "max_cluster_size": max(counts.values()),
        }
    )

# print comparison summary table
summary_df = pd.DataFrame(summary_rows)
print("\nclustering comparison summary:")
print(summary_df.to_string(index=False))

# verification checks without assert
print("\nrunning verification checks:")
print(f"assignments row count matches 13611: {len(assignments_df) == 13611}")
print(f"all 4 configurations generated: {assignments_df.shape[1] == 5}")
all_seven = all(assignments_df[col].nunique() == 7 for col in configs.keys())
print(f"every configuration produced exactly 7 clusters: {all_seven}")
no_missing = assignments_df.isnull().sum().sum() == 0
print(f"no missing cluster assignments: {no_missing}")

# save cluster assignments for visualization and interpretation in next script
os.makedirs("results", exist_ok=True)
output_path = os.path.join("results", "cluster_assignments.csv")
assignments_df.to_csv(output_path, index=False)
print(f"\nsaved cluster assignments to {output_path}")


'''
to run, use command in terminal:

../.venv/bin/python scripts/step3.py

'''