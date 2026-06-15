"""
Classification Module
Customer Intelligence System
Includes: Logistic Regression, Decision Tree, SVM, KNN, Naive Bayes
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


CLASSIFIERS = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB(),
}


class ClassificationSystem:
    """Train and evaluate multiple classification algorithms."""

    def __init__(self, output_dir: str = 'outputs'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.results = {}
        self.trained_models = {}

    def evaluate_model(self, model, X_train, X_test, y_train, y_test,
                       name: str) -> dict:
        """Fit a model and return comprehensive metrics."""
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') \
            else model.decision_function(X_test)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')

        metrics = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_prob),
            'cv_f1_mean': cv_scores.mean(),
            'cv_f1_std': cv_scores.std(),
            'y_pred': y_pred,
            'y_prob': y_prob,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'report': classification_report(y_test, y_pred)
        }
        self.trained_models[name] = model
        return metrics

    def run_all(self, X_train, X_test, y_train, y_test) -> pd.DataFrame:
        """Train all classifiers and collect results."""
        print("\n========== CLASSIFICATION RESULTS ==========")
        for name, clf in CLASSIFIERS.items():
            m = self.evaluate_model(clf, X_train, X_test, y_train, y_test, name)
            self.results[name] = m
            print(f"{name:22s} | Acc: {m['accuracy']:.3f} | F1: {m['f1']:.3f} "
                  f"| AUC: {m['roc_auc']:.3f} | CV-F1: {m['cv_f1_mean']:.3f}±{m['cv_f1_std']:.3f}")

        summary = pd.DataFrame([
            {
                'Model': k,
                'Accuracy': v['accuracy'],
                'Precision': v['precision'],
                'Recall': v['recall'],
                'F1-Score': v['f1'],
                'ROC-AUC': v['roc_auc'],
                'CV-F1 Mean': v['cv_f1_mean'],
                'CV-F1 Std': v['cv_f1_std'],
            }
            for k, v in self.results.items()
        ]).sort_values('F1-Score', ascending=False).reset_index(drop=True)

        print("\n[INFO] Best model:", summary.iloc[0]['Model'])
        return summary

    def plot_confusion_matrices(self, y_test):
        """Grid of confusion matrices for all classifiers."""
        n = len(self.results)
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()
        for i, (name, m) in enumerate(self.results.items()):
            sns.heatmap(m['confusion_matrix'], annot=True, fmt='d', ax=axes[i],
                        cmap='Blues', linewidths=0.5)
            axes[i].set_title(f'{name}\nF1={m["f1"]:.3f}', fontsize=11)
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        plt.suptitle('Confusion Matrices — All Classifiers', fontsize=15, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'confusion_matrices.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def plot_roc_curves(self, y_test):
        """Overlaid ROC curves."""
        plt.figure(figsize=(9, 7))
        for name, m in self.results.items():
            fpr, tpr, _ = roc_curve(y_test, m['y_prob'])
            plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={m['roc_auc']:.3f})")
        plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random')
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves — All Classifiers', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(alpha=0.3)
        path = os.path.join(self.output_dir, 'roc_curves.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def plot_metrics_comparison(self, summary: pd.DataFrame):
        """Grouped bar chart comparing classifier metrics."""
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        x = np.arange(len(summary))
        width = 0.15
        colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0']

        fig, ax = plt.subplots(figsize=(14, 7))
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            ax.bar(x + i * width, summary[metric], width, label=metric, color=color, alpha=0.85)

        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(summary['Model'], rotation=15, ha='right', fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Classification Metrics Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        path = os.path.join(self.output_dir, 'metrics_comparison.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def save_best_model(self, summary: pd.DataFrame):
        """Persist the best model to disk."""
        best = summary.iloc[0]['Model']
        model = self.trained_models[best]
        path = os.path.join(self.output_dir, 'best_classifier.pkl')
        joblib.dump(model, path)
        print(f"[INFO] Best classifier saved: {path} ({best})")
        return path
