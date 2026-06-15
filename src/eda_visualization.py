"""
EDA & Visualization Module
Customer Intelligence System
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

NUMERIC_COLS = ['child_mort', 'exports', 'health', 'imports',
                'income', 'inflation', 'life_expec', 'total_fer', 'gdpp']


class EDAVisualizer:
    def __init__(self, output_dir: str = 'outputs'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_theme(style='whitegrid', palette='muted')

    def plot_distributions(self, df: pd.DataFrame):
        """Histogram + KDE for every numeric feature."""
        cols = [c for c in NUMERIC_COLS if c in df.columns]
        n = len(cols)
        fig, axes = plt.subplots(3, 3, figsize=(16, 12))
        axes = axes.flatten()
        for i, col in enumerate(cols):
            sns.histplot(df[col], kde=True, ax=axes[i], color='steelblue', bins=25)
            axes[i].set_title(col, fontsize=11, fontweight='bold')
            axes[i].set_xlabel('')
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        plt.suptitle('Feature Distributions', fontsize=15, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'distributions.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def plot_correlation_matrix(self, df: pd.DataFrame):
        cols = [c for c in NUMERIC_COLS if c in df.columns]
        corr = df[cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        fig, ax = plt.subplots(figsize=(11, 9))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                    ax=ax, linewidths=0.5, vmin=-1, vmax=1,
                    cbar_kws={'shrink': 0.8})
        ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'correlation_matrix.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def plot_boxplots(self, df: pd.DataFrame):
        """Box-plots coloured by development status (if available)."""
        cols = [c for c in NUMERIC_COLS if c in df.columns]
        hue = 'is_developed' if 'is_developed' in df.columns else None
        n = len(cols)
        fig, axes = plt.subplots(3, 3, figsize=(16, 12))
        axes = axes.flatten()
        for i, col in enumerate(cols):
            if hue:
                df_plot = df.copy()
                df_plot[hue] = df_plot[hue].astype(str)
                sns.boxplot(data=df_plot, x=hue, y=col, ax=axes[i],
                            palette={'0': '#E57373', '1': '#64B5F6'})
                axes[i].set_xticklabels(['Developing', 'Developed'])
                axes[i].set_xlabel('')
            else:
                sns.boxplot(data=df, y=col, ax=axes[i], color='steelblue')
            axes[i].set_title(col, fontsize=11, fontweight='bold')
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        plt.suptitle('Feature Distributions by Development Status', fontsize=15, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'boxplots.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def plot_pairplot(self, df: pd.DataFrame):
        """Pairplot for key features."""
        key = ['gdpp', 'income', 'life_expec', 'child_mort', 'inflation']
        key = [c for c in key if c in df.columns]
        hue = 'is_developed' if 'is_developed' in df.columns else None
        pp = sns.pairplot(df[key + ([hue] if hue else [])], hue=hue,
                          palette={0: '#E57373', 1: '#64B5F6'},
                          plot_kws={'alpha': 0.6}, diag_kind='kde')
        pp.fig.suptitle('Pair Plot — Key Economic Indicators', y=1.02,
                         fontsize=13, fontweight='bold')
        path = os.path.join(self.output_dir, 'pairplot.png')
        pp.fig.savefig(path, dpi=130, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def plot_target_distribution(self, y: np.ndarray):
        """Bar chart of target class distribution."""
        vals, counts = np.unique(y, return_counts=True)
        labels = ['Developing', 'Developed']
        colors = ['#EF5350', '#42A5F5']
        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(labels, counts, color=colors, edgecolor='white', linewidth=1.2)
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1, str(cnt),
                    ha='center', va='bottom', fontweight='bold', fontsize=12)
        ax.set_title('Target Class Distribution', fontsize=14, fontweight='bold')
        ax.set_ylabel('Count')
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        path = os.path.join(self.output_dir, 'target_distribution.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[PLOT] Saved: {path}")

    def run_all(self, df: pd.DataFrame, y=None):
        print("\n========== EDA VISUALIZATIONS ==========")
        self.plot_distributions(df)
        self.plot_correlation_matrix(df)
        self.plot_boxplots(df)
        self.plot_pairplot(df)
        if y is not None:
            self.plot_target_distribution(y)
        print("[INFO] EDA complete.\n")
