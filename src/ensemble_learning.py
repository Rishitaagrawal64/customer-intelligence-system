"""
Ensemble Learning Module
Customer Intelligence System
Includes: Random Forest, XGBoost, Gradient Boosting, AdaBoost, Voting, Stacking
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, VotingClassifier, StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve
)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class EnsembleLearning:
    """Train, tune, and evaluate ensemble models."""

    def __init__(self, output_dir: str = 'outputs'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.models = {}
        self.results = {}
        self._build_models()

    def _build_models(self):
        base_rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        base_xgb = XGBClassifier(n_estimators=100, learning_rate=0.1,
                                  use_label_encoder=False, eval_metric='logloss',
                                  random_state=42, verbosity=0)
        base_gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1,
                                              max_depth=4, random_state=42)
        base_ada = AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=42)

        voting = VotingClassifier(
            estimators=[('rf', base_rf), ('xgb', base_xgb), ('gb', base_gb)],
            voting='soft'
        )

        stacking = StackingClassifier(
            estimators=[
                ('rf', RandomForestClassifier(n_estimators=50, random_state=42)),
                ('xgb', XGBClassifier(n_estimators=50, use_label_encoder=False,
                                       eval_metric='logloss', random_state=42, verbosity=0)),
                ('gb', GradientBoostingClassifier(n_estimators=50, random_state=42))
            ],
            final_estimator=LogisticRegression(max_iter=1000),
            cv=5
        )

        self.models = {
            'Random Forest': base_rf,
            'XGBoost': base_xgb,
            'Gradient Boosting': base_gb,
            'AdaBoost': base_ada,
            'Voting Ensemble': voting,
            'Stacking Ensemble': stacking,
        }

    def tune_random_forest(self, X_train, y_train) -> RandomForestClassifier:
        """Quick GridSearch for Random Forest."""
        print("[INFO] Tuning Random Forest ...")
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5],
        }
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        gs = GridSearchCV(
            RandomForestClassifier(random_state=42, n_jobs=-1),
            param_grid, cv=cv, scoring='f1', n_jobs=-1, verbose=0
        )
        gs.fit(X_train, y_train)
        print(f"[INFO] Best RF params: {gs.best_params_} | CV-F1: {gs.best_score_:.3f}")
        return gs.best_estimator_

    def tune_xgboost(self, X_train, y_train) -> XGBClassifier:
        """Quick GridSearch for XGBoost."""
        print("[INFO] Tuning XGBoost ...")
        param_grid = {
            'n_estimators': [100, 200],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5],
        }
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        gs = GridSearchCV(
            XGBClassifier(use_label_encoder=False, eval_metric='logloss',
                           random_state=42, verbosity=0),
            param_grid, cv=cv, scoring='f1', n_jobs=-1, verbose=0
        )
        gs.fit(X_train, y_train)
        print(f"[INFO] Best XGB params: {gs.best_params_} | CV-F1: {gs.best_score_:.3f}")
        return gs.best_estimator_

    def evaluate(self, model, X_train, X_test, y_train, y_test, name: str) -> dict:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')

        return {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_prob),
            'cv_f1_mean': cv_scores.mean(),
            'cv_f1_std': cv_scores.std(),
            'y_pred': y_pred,
            'y_prob': y_prob,
            'cm': confusion_matrix(y_test, y_pred),
            'report': classification_report(y_test, y_pred)
        }

    def run_all(self, X_train, X_test, y_train, y_test,
                tune: bool = True) -> pd.DataFrame:
        """Train all ensemble models (with optional tuning)."""
        if tune:
            self.models['Random Forest'] = self.tune_random_forest(X_train, y_train)
            self.models['XGBoost'] = self.tune_xgboost(X_train, y_train)

        print("\n========== ENSEMBLE LEARNING RESULTS ==========")
        for name, model in self.models.items():
            m = self.evaluate(model, X_train, X_test, y_train, y_test, name)
            self.results[name] = m
            print(f"{name:22s} | Acc: {m['accuracy']:.3f} | F1: {m['f1']:.3f} "
                  f"| AUC: {m['roc_auc']:.3f} | CV-F1: {m['cv_f1_mean']:.3f}±{m['cv_f1_std']:.3f}")

        summary = pd.DataFrame([
            {
                'Model': k,
                'Accuracy': v['accuracy'],
                'F1-Score': v['f1'],
                'ROC-AUC': v['roc_auc'],
                'CV-F1 Mean': v['cv_f1_mean'],
                'CV-F1 Std': v['cv_f1_std'],
            }
            for k, v in self.results.items()
        ]).sort_values('F1-Score', ascending=False).reset_index(drop=True)

        print(f"\n[INFO] Best ensemble: {summary.iloc[0]['Model']}")
        return summary

    def plot_feature_importance(self, feature_names: list):
        """Feature importance for tree-based ensembles."""
        tree_models = {k: v for k, v in self.results.items()
                       if hasattr(v['model'], 'feature_importances_')}
        if not tree_models:
            return

        fig, axes = plt.subplots(1, len(tree_models),
                                 figsize=(7 * len(tree_models), 7))
        if len(tree_models) == 1:
            axes = [axes]

        for ax, (name, m) in zip(axes, tree_models.items()):
            imp = pd.Series(m['model'].feature_importances_, index=feature_names)
            imp.sort_values().tail(15).plot(kind='barh', ax=ax, color='steelblue')
            ax.set_title(f'{name}\nFeature Importance', fontsize=12, fontweight='bold')
            ax.set_xlabel('Importance')

        plt.tight_layout()
        path = os.path.join(self.output_dir, 'feature_importance.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def plot_roc_comparison(self, y_test):
        """ROC curves for ensemble models."""
        plt.figure(figsize=(9, 7))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        for (name, m), color in zip(self.results.items(), colors):
            fpr, tpr, _ = roc_curve(y_test, m['y_prob'])
            plt.plot(fpr, tpr, lw=2, color=color,
                     label=f"{name} (AUC={m['roc_auc']:.3f})")
        plt.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random')
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves — Ensemble Models', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=9)
        plt.grid(alpha=0.3)
        path = os.path.join(self.output_dir, 'ensemble_roc.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def plot_learning_curves(self, X_train, y_train):
        """Learning curve for best RF and XGB."""
        from sklearn.model_selection import learning_curve
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for ax, name in zip(axes, ['Random Forest', 'XGBoost']):
            if name not in self.results:
                continue
            model = self.results[name]['model']
            sizes, train_scores, val_scores = learning_curve(
                model, X_train, y_train, cv=5,
                train_sizes=np.linspace(0.1, 1.0, 8), scoring='f1', n_jobs=-1
            )
            ax.plot(sizes, train_scores.mean(axis=1), 'o-', label='Train F1', color='#2196F3')
            ax.fill_between(sizes, train_scores.mean(1) - train_scores.std(1),
                             train_scores.mean(1) + train_scores.std(1), alpha=0.15, color='#2196F3')
            ax.plot(sizes, val_scores.mean(axis=1), 'o-', label='Val F1', color='#FF5722')
            ax.fill_between(sizes, val_scores.mean(1) - val_scores.std(1),
                             val_scores.mean(1) + val_scores.std(1), alpha=0.15, color='#FF5722')
            ax.set_title(f'Learning Curve — {name}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Training Samples')
            ax.set_ylabel('F1 Score')
            ax.legend()
            ax.grid(alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self.output_dir, 'learning_curves.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def save_best_model(self, summary: pd.DataFrame) -> str:
        best = summary.iloc[0]['Model']
        model = self.results[best]['model']
        path = os.path.join(self.output_dir, 'best_ensemble.pkl')
        joblib.dump(model, path)
        print(f"[INFO] Best ensemble saved: {path} ({best})")
        return path
