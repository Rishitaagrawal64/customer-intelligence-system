"""
Clustering Module
Customer Intelligence System
Includes: K-Means, DBSCAN, Hierarchical, GMM
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
import os
warnings.filterwarnings('ignore')


CLUSTER_PALETTE = [
    '#E53935', '#1E88E5', '#43A047', '#FB8C00',
    '#8E24AA', '#00ACC1', '#F4511E', '#6D4C41'
]


class CustomerClustering:
    """Segment customers using multiple unsupervised algorithms."""

    def __init__(self, output_dir: str = 'outputs'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.results = {}
        self.pca = PCA(n_components=2, random_state=42)
        self.X_2d = None

    def find_optimal_k(self, X: np.ndarray, k_range=range(2, 11)) -> int:
        """Elbow + silhouette method to choose optimal K."""
        inertias, silhouettes = [], []
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X)
            inertias.append(km.inertia_)
            silhouettes.append(silhouette_score(X, labels))

        # Elbow: largest drop in inertia
        diffs = np.diff(inertias)
        elbow_k = list(k_range)[np.argmin(diffs) + 1]
        silhouette_k = list(k_range)[np.argmax(silhouettes)]
        optimal_k = silhouette_k  # silhouette is more reliable

        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        ax1.plot(list(k_range), inertias, 'bo-', lw=2)
        ax1.axvline(optimal_k, color='red', ls='--', label=f'Optimal K={optimal_k}')
        ax1.set_title('Elbow Method', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Number of Clusters (K)')
        ax1.set_ylabel('Inertia')
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.plot(list(k_range), silhouettes, 'go-', lw=2)
        ax2.axvline(optimal_k, color='red', ls='--', label=f'Optimal K={optimal_k}')
        ax2.set_title('Silhouette Score', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Number of Clusters (K)')
        ax2.set_ylabel('Silhouette Score')
        ax2.legend()
        ax2.grid(alpha=0.3)

        plt.suptitle('Optimal Cluster Selection', fontsize=14, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'optimal_k.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[INFO] Optimal K = {optimal_k} | [PLOT] Saved: {path}")
        return optimal_k

    def _metrics(self, X: np.ndarray, labels: np.ndarray) -> dict:
        valid = labels[labels != -1]
        X_valid = X[labels != -1]
        n_clusters = len(set(valid))
        if n_clusters < 2:
            return {'silhouette': np.nan, 'davies_bouldin': np.nan, 'calinski': np.nan}
        return {
            'silhouette': silhouette_score(X_valid, valid),
            'davies_bouldin': davies_bouldin_score(X_valid, valid),
            'calinski': calinski_harabasz_score(X_valid, valid),
        }

    def run_kmeans(self, X: np.ndarray, k: int) -> np.ndarray:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        m = self._metrics(X, labels)
        self.results['K-Means'] = {'labels': labels, 'model': km, **m,
                                    'n_clusters': k}
        print(f"[K-Means]       K={k} | Silhouette={m['silhouette']:.3f} "
              f"| DB={m['davies_bouldin']:.3f} | CH={m['calinski']:.1f}")
        return labels

    def run_dbscan(self, X: np.ndarray, eps: float = 0.5,
                   min_samples: int = 5) -> np.ndarray:
        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(X)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = (labels == -1).sum()
        m = self._metrics(X, labels)
        self.results['DBSCAN'] = {'labels': labels, 'model': db, **m,
                                   'n_clusters': n_clusters, 'n_noise': n_noise}
        print(f"[DBSCAN]        Clusters={n_clusters} | Noise={n_noise} "
              f"| Silhouette={m['silhouette']:.3f}")
        return labels

    def run_hierarchical(self, X: np.ndarray, k: int) -> np.ndarray:
        hc = AgglomerativeClustering(n_clusters=k, linkage='ward')
        labels = hc.fit_predict(X)
        m = self._metrics(X, labels)
        self.results['Hierarchical'] = {'labels': labels, 'model': hc, **m,
                                         'n_clusters': k}
        print(f"[Hierarchical]  K={k} | Silhouette={m['silhouette']:.3f} "
              f"| DB={m['davies_bouldin']:.3f}")
        return labels

    def run_gmm(self, X: np.ndarray, k: int) -> np.ndarray:
        gmm = GaussianMixture(n_components=k, random_state=42, n_init=5)
        gmm.fit(X)
        labels = gmm.predict(X)
        m = self._metrics(X, labels)
        self.results['GMM'] = {'labels': labels, 'model': gmm, **m,
                                'n_clusters': k}
        print(f"[GMM]           K={k} | Silhouette={m['silhouette']:.3f} "
              f"| DB={m['davies_bouldin']:.3f}")
        return labels

    def run_all(self, X: np.ndarray) -> pd.DataFrame:
        print("\n========== CLUSTERING RESULTS ==========")
        k = self.find_optimal_k(X)
        self.run_kmeans(X, k)
        self.run_dbscan(X, eps=0.5, min_samples=4)
        self.run_hierarchical(X, k)
        self.run_gmm(X, k)
        self.X_2d = self.pca.fit_transform(X)

        summary = pd.DataFrame([
            {
                'Algorithm': name,
                'N Clusters': r['n_clusters'],
                'Silhouette': r['silhouette'],
                'Davies-Bouldin': r['davies_bouldin'],
                'Calinski-Harabasz': r['calinski'],
            }
            for name, r in self.results.items()
        ])
        return summary

    def plot_cluster_scatter(self):
        """2-D PCA scatter for each algorithm."""
        n = len(self.results)
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        axes = axes.flatten()

        for i, (name, r) in enumerate(self.results.items()):
            labels = r['labels']
            unique_labels = sorted(set(labels))
            for lbl in unique_labels:
                mask = labels == lbl
                color = '#888888' if lbl == -1 else CLUSTER_PALETTE[lbl % len(CLUSTER_PALETTE)]
                label_str = 'Noise' if lbl == -1 else f'Cluster {lbl}'
                axes[i].scatter(self.X_2d[mask, 0], self.X_2d[mask, 1],
                                c=color, label=label_str, alpha=0.75, s=55, edgecolors='white', lw=0.3)
            axes[i].set_title(f'{name}  (K={r["n_clusters"]})\n'
                              f'Silhouette={r["silhouette"]:.3f}',
                              fontsize=11, fontweight='bold')
            axes[i].set_xlabel('PCA 1')
            axes[i].set_ylabel('PCA 2')
            axes[i].legend(fontsize=8, loc='upper right')
            axes[i].grid(alpha=0.2)

        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)

        plt.suptitle('Cluster Visualizations (PCA 2-D Projection)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'cluster_scatter.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def plot_dendrogram(self, X: np.ndarray):
        """Hierarchical dendrogram."""
        plt.figure(figsize=(14, 6))
        linked = linkage(X, method='ward')
        dendrogram(linked, truncate_mode='level', p=5, color_threshold=3,
                   above_threshold_color='grey')
        plt.title('Hierarchical Clustering Dendrogram', fontsize=14, fontweight='bold')
        plt.xlabel('Sample Index / Cluster')
        plt.ylabel('Distance')
        plt.grid(axis='y', alpha=0.3)
        path = os.path.join(self.output_dir, 'dendrogram.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def plot_cluster_profiles(self, df: pd.DataFrame, feature_names: list):
        """Radar / heatmap profile for K-Means clusters."""
        if 'K-Means' not in self.results:
            return
        labels = self.results['K-Means']['labels']
        valid_feats = [f for f in feature_names if f in df.columns]
        df_copy = df[valid_feats].copy()
        df_copy['Cluster'] = labels

        profile = df_copy.groupby("Cluster")[valid_feats].mean()
        profile_norm = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)

        plt.figure(figsize=(14, 6))
        sns.heatmap(profile_norm.T, annot=True, fmt='.2f', cmap='RdYlGn',
                    linewidths=0.4, cbar_kws={'label': 'Normalised Mean'})
        plt.title('K-Means Cluster Profiles (Normalised Feature Means)',
                  fontsize=13, fontweight='bold')
        plt.xlabel('Cluster')
        plt.ylabel('Feature')
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'cluster_profiles.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def get_cluster_summary(self, df: pd.DataFrame,
                            feature_names: list) -> pd.DataFrame:
        """Descriptive stats per K-Means cluster with country list."""
        if 'K-Means' not in self.results:
            return pd.DataFrame()
        labels = self.results['K-Means']['labels']
        df_copy = df.copy()
        df_copy['Cluster'] = labels

        summary_rows = []
        for k in sorted(df_copy['Cluster'].unique()):
            sub = df_copy[df_copy['Cluster'] == k]
            countries = ', '.join(sub['country'].tolist()[:8]) + \
                        (f' ... (+{len(sub)-8} more)' if len(sub) > 8 else '')
            row = {'Cluster': k, 'Count': len(sub), 'Countries (sample)': countries}
            for f in ['gdpp', 'income', 'life_expec', 'child_mort', 'inflation']:
                if f in sub.columns:
                    row[f'mean_{f}'] = sub[f].mean().round(2)
            summary_rows.append(row)

        return pd.DataFrame(summary_rows)
