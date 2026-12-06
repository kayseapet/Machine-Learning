# Step 2: Feature Standardization & PCA -- Cumulative Variance Threshold

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# load cleaned dataset from previous script
input_path = os.path.join("results", "clean_beans.csv")
df = pd.read_csv(input_path)
feature_cols = [col for col in df.columns if col != "sample_id"]

# standardize all 16 numerical features
scaler = StandardScaler()
scaled_array = scaler.fit_transform(df[feature_cols])

# fit full pca across all 16 components
pca_full = PCA(random_state=42)
pca_scores = pca_full.fit_transform(scaled_array)

evr = pca_full.explained_variance_ratio_
cum_evr = np.cumsum(evr)

print("explained variance ratio per component:")
for idx, (var, cum_var) in enumerate(zip(evr, cum_evr), start=1):
    print(f"pc{idx:02d}: individual = {var:.4f}, cumulative = {cum_var:.4f}")

# select smallest p meeting 95% cumulative explained variance threshold
threshold = 0.95
p = int(np.argmax(cum_evr >= threshold) + 1)
selected_cum_var = cum_evr[p - 1]
print(f"\nselected p = {p} components for {threshold * 100:.0f}% threshold (cumulative variance = {selected_cum_var:.4f})")

# extract p-dimensional matrix for clustering and 2d projection for plotting
pca_clustering_array = pca_scores[:, :p]
pca_2d_viz_array = pca_scores[:, :2]

# verification checks without assert
max_mean_err = np.max(np.abs(np.mean(scaled_array, axis=0)))
max_std_err = np.max(np.abs(np.std(scaled_array, axis=0) - 1.0))

print("\nrunning verification checks:")
print(f"standardized means close to 0 (max error {max_mean_err:.6f}): {max_mean_err < 1e-6}")
print(f"standardized stds close to 1 (max error {max_std_err:.6f}): {max_std_err < 1e-6}")
print(f"standardized array shape matches (13611, 16): {scaled_array.shape == (13611, 16)}")
print(f"pca clustering array shape matches (13611, {p}): {pca_clustering_array.shape == (13611, p)}")
print(f"pca 2d viz array shape matches (13611, 2): {pca_2d_viz_array.shape == (13611, 2)}")


'''
to run, use command in terminal:

../.venv/bin/python scripts/step2.py

'''