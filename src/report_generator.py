"""
Report Generator
Customer Intelligence System
Produces a comprehensive HTML report.
"""

import os
import base64
from datetime import datetime
import pandas as pd


def _img_tag(path: str, alt: str = '', width: str = '100%') -> str:
    """Embed image as base64 in HTML."""
    if not os.path.exists(path):
        return f'<p style="color:grey">[Image not found: {path}]</p>'
    with open(path, 'rb') as f:
        data = base64.b64encode(f.read()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{alt}" style="width:{width};border-radius:8px;margin:8px 0">'


def _df_to_html(df: pd.DataFrame) -> str:
    return df.to_html(index=False, border=0,
                      classes='summary-table',
                      float_format=lambda x: f'{x:.4f}')


CSS = """
body { font-family: 'Segoe UI', Arial, sans-serif; background: #f4f6fb; color: #222; margin: 0; }
.container { max-width: 1100px; margin: 0 auto; padding: 30px 20px; }
h1 { background: linear-gradient(135deg, #1565C0, #0288D1); color: white;
     padding: 30px; border-radius: 12px; text-align: center; margin-bottom: 30px; }
h2 { color: #1565C0; border-left: 5px solid #0288D1; padding-left: 12px; margin-top: 40px; }
h3 { color: #37474F; margin-top: 24px; }
.card { background: white; border-radius: 10px; padding: 24px; margin: 18px 0;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08); }
.badge { display:inline-block; padding:4px 12px; border-radius:20px; font-size:12px;
         font-weight:bold; margin:3px; }
.badge-blue { background:#E3F2FD; color:#1565C0; }
.badge-green { background:#E8F5E9; color:#2E7D32; }
.badge-orange { background:#FFF3E0; color:#E65100; }
.summary-table { border-collapse: collapse; width: 100%; font-size: 14px; }
.summary-table th { background: #1565C0; color: white; padding: 10px 14px; text-align: left; }
.summary-table td { padding: 9px 14px; border-bottom: 1px solid #EEE; }
.summary-table tr:hover td { background: #F5F5F5; }
.metric-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
.metric-box { background: linear-gradient(135deg, #1565C0, #0288D1); color: white;
              border-radius: 10px; padding: 18px; text-align: center; }
.metric-box .val { font-size: 26px; font-weight: bold; }
.metric-box .lbl { font-size: 12px; opacity: 0.85; margin-top: 4px; }
.insight { background: #E8F5E9; border-left: 4px solid #43A047;
           padding: 14px 18px; border-radius: 6px; margin: 12px 0; font-size: 14px; }
footer { text-align: center; color: #888; margin-top: 50px; font-size: 13px; }
"""


def generate_report(
    output_dir: str,
    clf_summary: pd.DataFrame,
    ensemble_summary: pd.DataFrame,
    cluster_summary: pd.DataFrame,
    cluster_profiles: pd.DataFrame,
    data_stats: dict,
) -> str:
    imgs = {
        'distributions': os.path.join(output_dir, 'distributions.png'),
        'correlation': os.path.join(output_dir, 'correlation_matrix.png'),
        'boxplots': os.path.join(output_dir, 'boxplots.png'),
        'pairplot': os.path.join(output_dir, 'pairplot.png'),
        'target_dist': os.path.join(output_dir, 'target_distribution.png'),
        'confusion': os.path.join(output_dir, 'confusion_matrices.png'),
        'roc': os.path.join(output_dir, 'roc_curves.png'),
        'metrics': os.path.join(output_dir, 'metrics_comparison.png'),
        'feat_imp': os.path.join(output_dir, 'feature_importance.png'),
        'ens_roc': os.path.join(output_dir, 'ensemble_roc.png'),
        'learning': os.path.join(output_dir, 'learning_curves.png'),
        'optimal_k': os.path.join(output_dir, 'optimal_k.png'),
        'scatter': os.path.join(output_dir, 'cluster_scatter.png'),
        'dendrogram': os.path.join(output_dir, 'dendrogram.png'),
        'profiles': os.path.join(output_dir, 'cluster_profiles.png'),
    }

    best_clf = clf_summary.iloc[0]
    best_ens = ensemble_summary.iloc[0]
    best_cluster = cluster_summary.sort_values('Silhouette', ascending=False).iloc[0]
    n_rows, n_cols = data_stats['shape']

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Customer Intelligence System — Report</title>
<style>{CSS}</style>
</head>
<body>
<div class="container">

<h1>
  🌍 Customer Intelligence System<br>
  <span style="font-size:18px;font-weight:normal;opacity:0.9">
    Classification · Ensemble Learning · Clustering
  </span>
</h1>

<!-- KEY METRICS -->
<div class="card">
  <h2>📊 Executive Summary</h2>
  <div class="metric-grid">
    <div class="metric-box">
      <div class="val">{n_rows}</div><div class="lbl">Countries</div>
    </div>
    <div class="metric-box">
      <div class="val">{n_cols}</div><div class="lbl">Features</div>
    </div>
    <div class="metric-box">
      <div class="val">{best_ens['F1-Score']:.3f}</div>
      <div class="lbl">Best Ensemble F1</div>
    </div>
    <div class="metric-box">
      <div class="val">{best_cluster['Silhouette']:.3f}</div>
      <div class="lbl">Best Silhouette</div>
    </div>
  </div>
  <div style="margin-top:18px">
    <span class="badge badge-blue">Best Classifier: {best_clf['Model']}</span>
    <span class="badge badge-green">Best Ensemble: {best_ens['Model']}</span>
    <span class="badge badge-orange">Best Clustering: {best_cluster['Algorithm']}</span>
  </div>
</div>

<!-- EDA -->
<h2>🔍 Exploratory Data Analysis</h2>
<div class="card">
  <h3>Feature Distributions</h3>
  {_img_tag(imgs['distributions'])}
  <h3>Correlation Matrix</h3>
  {_img_tag(imgs['correlation'])}
  <h3>Box Plots by Development Status</h3>
  {_img_tag(imgs['boxplots'])}
  <h3>Pair Plot — Key Indicators</h3>
  {_img_tag(imgs['pairplot'])}
  <h3>Target Class Balance</h3>
  {_img_tag(imgs['target_dist'], width='420px')}
</div>

<!-- CLASSIFICATION -->
<h2>🤖 Classification Models</h2>
<div class="card">
  <h3>Performance Summary</h3>
  {_df_to_html(clf_summary)}
  <h3>Confusion Matrices</h3>
  {_img_tag(imgs['confusion'])}
  <h3>ROC Curves</h3>
  {_img_tag(imgs['roc'])}
  <h3>Metrics Comparison</h3>
  {_img_tag(imgs['metrics'])}
  <div class="insight">
    ✅ Best classifier: <strong>{best_clf['Model']}</strong> —
    Accuracy <strong>{best_clf['Accuracy']:.3f}</strong> |
    F1 <strong>{best_clf['F1-Score']:.3f}</strong> |
    ROC-AUC <strong>{best_clf['ROC-AUC']:.3f}</strong>
  </div>
</div>

<!-- ENSEMBLE -->
<h2>🌲 Ensemble Learning</h2>
<div class="card">
  <h3>Performance Summary</h3>
  {_df_to_html(ensemble_summary)}
  <h3>Feature Importance</h3>
  {_img_tag(imgs['feat_imp'])}
  <h3>ROC Curves</h3>
  {_img_tag(imgs['ens_roc'])}
  <h3>Learning Curves</h3>
  {_img_tag(imgs['learning'])}
  <div class="insight">
    ✅ Best ensemble: <strong>{best_ens['Model']}</strong> —
    Accuracy <strong>{best_ens['Accuracy']:.3f}</strong> |
    F1 <strong>{best_ens['F1-Score']:.3f}</strong> |
    ROC-AUC <strong>{best_ens['ROC-AUC']:.3f}</strong>
  </div>
</div>

<!-- CLUSTERING -->
<h2>🗂️ Clustering & Segmentation</h2>
<div class="card">
  <h3>Optimal K Selection</h3>
  {_img_tag(imgs['optimal_k'])}
  <h3>Algorithm Comparison</h3>
  {_df_to_html(cluster_summary)}
  <h3>Cluster Visualizations (PCA 2-D)</h3>
  {_img_tag(imgs['scatter'])}
  <h3>Hierarchical Dendrogram</h3>
  {_img_tag(imgs['dendrogram'])}
  <h3>K-Means Cluster Profiles</h3>
  {_img_tag(imgs['profiles'])}
  <h3>Cluster Summary</h3>
  {_df_to_html(cluster_profiles)}
  <div class="insight">
    ✅ Best clustering: <strong>{best_cluster['Algorithm']}</strong> —
    Silhouette <strong>{best_cluster['Silhouette']:.3f}</strong>
  </div>
</div>

<footer>
  <p>Customer Intelligence System · Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} ·
  Powered by scikit-learn &amp; XGBoost</p>
</footer>

</div>
</body>
</html>"""

    path = os.path.join(output_dir, 'report.html')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"[REPORT] Saved: {path}")
    return path
