# Step 4:
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# load cleaned original features and cluster assignments
clean_df = pd.read_csv(os.path.join("results", "clean_beans.csv"))
assign_df = pd.read_csv(os.path.join("results", "cluster_assignments.csv"))
feature_cols = [col for col in clean_df.columns if col != "sample_id"]

# recompute 2d pca projection independently strictly for visualization
scaler = StandardScaler()
scaled_array = scaler.fit_transform(clean_df[feature_cols])

pca_2d = PCA(n_components=2, random_state=42)
coords_2d = pca_2d.fit_transform(scaled_array)
var_2d = pca_2d.explained_variance_ratio_
print(f"2d visualization pca explained variance: pc1={var_2d[0]:.4f}, pc2={var_2d[1]:.4f}, total={sum(var_2d):.4f}")

# generate and save 2d pca plots for each method's selected configuration
selected_configs = [
    ("kmeans_pca", "K-Means (K=7) on 4D PCA Space - 2D Projection", "kmeans_pca_2d.png"),
    ("agg_ward_pca", "Agglomerative Ward (K=7) on 4D PCA Space - 2D Projection", "agg_ward_pca_2d.png"),
]

os.makedirs("results", exist_ok=True)
for col_name, plot_title, filename in selected_configs:
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        coords_2d[:, 0],
        coords_2d[:, 1],
        c=assign_df[col_name],
        cmap="tab10",
        s=8,
        alpha=0.7,
    )
    plt.xlabel(f"PC1 ({var_2d[0] * 100:.2f}% variance)")
    plt.ylabel(f"PC2 ({var_2d[1] * 100:.2f}% variance)")
    plt.title(plot_title)
    plt.colorbar(scatter, label="Cluster ID")
    plt.tight_layout()
    plot_path = os.path.join("results", filename)
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"saved 2d pca plot to {plot_path}")

# summarize original unstandardized features per cluster for winning model (kmeans_pca)
summary_df = clean_df[feature_cols].copy()
summary_df["cluster_id"] = assign_df["kmeans_pca"]

cluster_counts = summary_df["cluster_id"].value_counts().sort_index()
cluster_means = summary_df.groupby("cluster_id")[feature_cols].mean()
cluster_means.insert(0, "count", cluster_counts)

print("\noriginal feature means by cluster (kmeans_pca):")
print(cluster_means.round(4).to_string())

# export final cluster assignments csv in exact required format
final_df = pd.DataFrame(
    {
        "sample_id": clean_df["sample_id"],
        "Class_id": assign_df["kmeans_pca"].astype(int),
    }
)
final_output_path = "Peters_DryBeanClusters.csv"
final_df.to_csv(final_output_path, index=False)

# verification checks without assert
print("\nrunning verification checks:")
print(f"final csv row count matches 13611: {len(final_df) == 13611}")
print(f"final csv columns match ['sample_id', 'Class_id']: {list(final_df.columns) == ['sample_id', 'Class_id']}")
print(f"sample_id preserved in exact 1..13611 order: {(final_df['sample_id'].values == clean_df['sample_id'].values).all()}")
print(f"unique cluster ids count matches 7: {final_df['Class_id'].nunique() == 7}")
print(f"no missing values in final csv: {final_df.isnull().sum().sum() == 0}")
print(f"\nsaved final cluster assignments to {final_output_path}")


'''
to run, use command in terminal:

../.venv/bin/python scripts/step4.py

'''