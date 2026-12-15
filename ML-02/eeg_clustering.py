"""
EEG Clustering (Unsupervised Learning)
Input: CSV with one observation/window per row and numeric EEG features in columns.
Optional label column is used ONLY for external evaluation, never for clustering.

Example:
python eeg_clustering.py --data data/eeg.csv --out results --label-col label
python eeg_clustering.py --data data/eeg.csv --out results --no-label
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


def load_csv(path, label_col=None, no_label=False):
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"CSV is empty: {path}")

    y = None
    if not no_label and label_col:
        if label_col not in df.columns:
            raise ValueError(f"Label column '{label_col}' not found. Columns: {list(df.columns)}")
        y = df[label_col].astype(str).to_numpy()
        df = df.drop(columns=[label_col])

    # Keep numeric columns only; categorical identifiers should not be clustered as numbers.
    numeric = df.select_dtypes(include=[np.number]).copy()
    if numeric.shape[1] == 0:
        raise ValueError("No numeric EEG feature columns found in CSV.")

    # Drop columns that are entirely missing or constant.
    numeric = numeric.dropna(axis=1, how="all")
    numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
    if numeric.shape[1] == 0:
        raise ValueError("No usable numeric columns remain after removing constant columns.")

    # If no explicit label column was supplied, don't guess that the last column is a label.
    return numeric, y


def preprocess(df, max_samples, seed, pca_var, max_pca):
    if max_samples > 0 and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed).sort_index()

    X = df.to_numpy(dtype=float)
    X = SimpleImputer(strategy="median").fit_transform(X)
    X_scaled = StandardScaler().fit_transform(X)

    max_components = min(max_pca, X_scaled.shape[0] - 1, X_scaled.shape[1])
    if max_components < 1:
        raise ValueError("Need at least 2 rows and 1 usable feature for PCA/clustering.")

    pca_full = PCA(n_components=max_components, random_state=seed)
    scores_full = pca_full.fit_transform(X_scaled)
    cumulative = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumulative, pca_var) + 1)
    n_components = min(n_components, max_components)
    Z = scores_full[:, :n_components]
    return X_scaled, Z, n_components, pca_full, cumulative


def choose_k(Z, kmin, kmax, seed):
    n = len(Z)
    upper = min(kmax, n - 1)
    lower = max(2, kmin)
    if upper < lower:
        raise ValueError("Not enough observations to test k. Need at least 3 rows.")
    rows = []
    for k in range(lower, upper + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)
        sil = silhouette_score(Z, labels, sample_size=min(n, 5000), random_state=seed)
        inertia = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z).inertia_
        rows.append({"k": k, "inertia": inertia, "silhouette": sil})
    result = pd.DataFrame(rows)
    best_k = int(result.loc[result["silhouette"].idxmax(), "k"])
    return best_k, result


def cluster_all(Z, k, seed):
    n = len(Z)
    out = {
        "kmeans": KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z),
        "gmm": GaussianMixture(n_components=k, random_state=seed).fit_predict(Z),
        "agglomerative": AgglomerativeClustering(n_clusters=k).fit_predict(Z),
    }
    # DBSCAN: estimate eps from a k-neighbor distance distribution.
    min_samples = min(10, max(2, n - 1))
    nn = NearestNeighbors(n_neighbors=min_samples).fit(Z)
    distances, _ = nn.kneighbors(Z)
    eps = float(np.percentile(distances[:, -1], 90))
    out["dbscan"] = DBSCAN(eps=max(eps, 1e-6), min_samples=min_samples).fit_predict(Z)
    return out


def score_clusters(Z, cluster_labels, y=None):
    labels = np.asarray(cluster_labels)
    non_noise = labels != -1
    unique = set(labels[non_noise])
    row = {
        "clusters_excluding_noise": len(unique),
        "noise_fraction": float(np.mean(labels == -1)),
    }
    if non_noise.sum() >= 3 and len(unique) >= 2:
        Z_eval = Z[non_noise]
        lab_eval = labels[non_noise]
        row["silhouette"] = silhouette_score(
            Z_eval, lab_eval, sample_size=min(len(Z_eval), 5000), random_state=0
        )
        row["davies_bouldin"] = davies_bouldin_score(Z_eval, lab_eval)
        row["calinski_harabasz"] = calinski_harabasz_score(Z_eval, lab_eval)
    else:
        row["silhouette"] = np.nan
        row["davies_bouldin"] = np.nan
        row["calinski_harabasz"] = np.nan

    if y is not None and len(y) == len(labels):
        row["ARI_vs_label"] = adjusted_rand_score(y, labels)
        row["NMI_vs_label"] = normalized_mutual_info_score(y, labels)
    return row


def save_plots(out_dir, Z, k_df, labels_by_method, y, seed):
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(k_df["k"], k_df["inertia"], "o-")
    axes[0].set_title("Elbow / Inertia")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[1].plot(k_df["k"], k_df["silhouette"], "o-")
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("Number of clusters (k)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "k_selection.png"), dpi=160)
    plt.close(fig)

    # PCA projection to 2D for visualization (not used to train clustering).
    if Z.shape[1] >= 2:
        vis = Z[:, :2]
    else:
        vis = np.column_stack([Z[:, 0], np.zeros(len(Z))])

    method = "kmeans"
    cluster_labels = labels_by_method[method]
    fig, axes = plt.subplots(1, 2 if y is not None else 1, figsize=(11 if y is not None else 6, 5))
    axes = np.atleast_1d(axes)
    sc = axes[0].scatter(vis[:, 0], vis[:, 1], c=cluster_labels, s=8, cmap="tab10")
    axes[0].set_title("EEG clusters (KMeans) - PCA projection")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    fig.colorbar(sc, ax=axes[0], label="Cluster")
    if y is not None:
        # Encode categorical labels for color only.
        y_codes, y_names = pd.factorize(y)
        sc2 = axes[1].scatter(vis[:, 0], vis[:, 1], c=y_codes, s=8, cmap="tab10")
        axes[1].set_title("Known labels (evaluation only)")
        axes[1].set_xlabel("PC1")
        axes[1].set_ylabel("PC2")
        fig.colorbar(sc2, ax=axes[1], label="Encoded label")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "clusters_pca.png"), dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Unsupervised clustering for numeric EEG CSV features")
    parser.add_argument("--data", required=True, help="Path to EEG CSV file")
    parser.add_argument("--out", default="results", help="Output directory")
    parser.add_argument("--label-col", default=None, help="Optional ground-truth label column name (excluded from clustering)")
    parser.add_argument("--no-label", action="store_true", help="Dataset has no known label column")
    parser.add_argument("--max-samples", type=int, default=10000, help="Maximum rows to sample; 0 means all rows")
    parser.add_argument("--k", type=int, default=0, help="Fixed cluster count; 0 selects k by silhouette")
    parser.add_argument("--kmin", type=int, default=2)
    parser.add_argument("--kmax", type=int, default=10)
    parser.add_argument("--pca-var", type=float, default=0.95)
    parser.add_argument("--max-pca", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df, y = load_csv(args.data, args.label_col, args.no_label)
    if y is not None and args.max_samples > 0 and len(df) > args.max_samples:
        # Match sampled rows to labels using the same deterministic sample.
        sampled_idx = df.sample(n=args.max_samples, random_state=args.seed).sort_index().index
        df = df.loc[sampled_idx]
        y = y[sampled_idx]
    print(f"Loaded: {len(df)} observations x {df.shape[1]} numeric features")
    if y is not None:
        print(f"Labels available for evaluation only: {len(np.unique(y))} classes")

    X_scaled, Z, n_components, pca, cumulative = preprocess(
        df, args.max_samples if y is None else 0, args.seed, args.pca_var, args.max_pca
    )
    print(f"PCA components retained: {n_components}")

    best_k, k_df = choose_k(Z, args.kmin, args.kmax, args.seed)
    k_df.to_csv(os.path.join(args.out, "k_selection.csv"), index=False)
    k = args.k if args.k > 0 else best_k
    if k < 2 or k >= len(Z):
        raise ValueError(f"k must be between 2 and number of observations-1 ({len(Z)-1})")
    print(f"Selected k={k} (silhouette-best k={best_k})")

    labels_by_method = cluster_all(Z, k, args.seed)
    metrics = pd.DataFrame({
        method: score_clusters(Z, labels, y)
        for method, labels in labels_by_method.items()
    }).T
    metrics.to_csv(os.path.join(args.out, "metrics.csv"))
    pd.DataFrame(labels_by_method).to_csv(os.path.join(args.out, "cluster_assignments.csv"), index=False)
    save_plots(args.out, Z, k_df, labels_by_method, y, args.seed)
    print(metrics.round(4).to_string())
    print(f"Completed. Results saved in: {args.out}")


if __name__ == "__main__":
    main()
