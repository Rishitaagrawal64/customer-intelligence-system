"""
Customer Intelligence System — Main Pipeline
=============================================
End-to-end pipeline:
  1. Data Loading & Preprocessing
  2. Exploratory Data Analysis
  3. Classification (LR, DT, SVM, KNN, NB)
  4. Ensemble Learning (RF, XGBoost, GB, AdaBoost, Voting, Stacking)
  5. Clustering (K-Means, DBSCAN, Hierarchical, GMM)
  6. HTML Report Generation
"""

import os
import sys
import warnings
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessing import DataPreprocessor
from eda_visualization import EDAVisualizer
from classification import ClassificationSystem
from ensemble_learning import EnsembleLearning
from clustering import CustomerClustering
from report_generator import generate_report

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'Country-data.csv')
OUT_DIR = os.path.join(BASE_DIR, 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    print("=" * 60)
    print("    CUSTOMER INTELLIGENCE SYSTEM")
    print("=" * 60)

    # ── 1. Load & Preprocess ──────────────────────────────────────
    preprocessor = DataPreprocessor()
    df_raw = preprocessor.load_data(DATA_PATH)
    data_stats = preprocessor.explore_data(df_raw)

    X, y, feature_names, df_processed = preprocessor.preprocess(df_raw, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[INFO] Train: {X_train.shape} | Test: {X_test.shape}")

    # ── 2. EDA ───────────────────────────────────────────────────
    eda = EDAVisualizer(output_dir=OUT_DIR)
    eda.run_all(df_processed, y)

    # ── 3. Classification ─────────────────────────────────────────
    clf_sys = ClassificationSystem(output_dir=OUT_DIR)
    clf_summary = clf_sys.run_all(X_train, X_test, y_train, y_test)
    clf_sys.plot_confusion_matrices(y_test)
    clf_sys.plot_roc_curves(y_test)
    clf_sys.plot_metrics_comparison(clf_summary)
    clf_sys.save_best_model(clf_summary)

    # ── 4. Ensemble Learning ──────────────────────────────────────
    ens = EnsembleLearning(output_dir=OUT_DIR)
    ens_summary = ens.run_all(X_train, X_test, y_train, y_test, tune=True)
    ens.plot_feature_importance(feature_names)
    ens.plot_roc_comparison(y_test)
    ens.plot_learning_curves(X_train, y_train)
    ens.save_best_model(ens_summary)

    # ── 5. Clustering ─────────────────────────────────────────────
    X_cluster, cluster_feats = preprocessor.get_clustering_features(df_raw)
    cluster_sys = CustomerClustering(output_dir=OUT_DIR)
    cluster_summary = cluster_sys.run_all(X_cluster)
    cluster_sys.plot_cluster_scatter()
    cluster_sys.plot_dendrogram(X_cluster)
    cluster_sys.plot_cluster_profiles(df_raw, cluster_feats)
    cluster_profiles = cluster_sys.get_cluster_summary(df_raw, cluster_feats)

    # ── 6. Report ─────────────────────────────────────────────────
    report_path = generate_report(
        output_dir=OUT_DIR,
        clf_summary=clf_summary,
        ensemble_summary=ens_summary,
        cluster_summary=cluster_summary,
        cluster_profiles=cluster_profiles,
        data_stats=data_stats,
    )

    # ── Save CSVs ─────────────────────────────────────────────────
    clf_summary.to_csv(os.path.join(OUT_DIR, 'classification_results.csv'), index=False)
    ens_summary.to_csv(os.path.join(OUT_DIR, 'ensemble_results.csv'), index=False)
    cluster_summary.to_csv(os.path.join(OUT_DIR, 'clustering_results.csv'), index=False)
    cluster_profiles.to_csv(os.path.join(OUT_DIR, 'cluster_profiles.csv'), index=False)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print(f"  Report       : {report_path}")
    print(f"  Outputs dir  : {OUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
