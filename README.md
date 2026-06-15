# 🌍 Customer Intelligence System

An end-to-end machine learning pipeline that applies **classification**, **ensemble learning**, and **clustering** to country-level socioeconomic data, producing actionable customer/market segmentation insights and a full HTML report.

---

## 📁 Project Structure

```
customer_intelligence/
├── data/
│   ├── Country-data.csv          # Raw dataset (167 countries, 9 features)
│   └── data-dictionary.csv       # Feature descriptions
├── src/
│   ├── data_preprocessing.py     # Feature engineering & scaling
│   ├── eda_visualization.py      # Distributions, correlations, pair plots
│   ├── classification.py         # LR, DT, SVM, KNN, Naive Bayes
│   ├── ensemble_learning.py      # RF, XGBoost, GB, AdaBoost, Voting, Stacking
│   ├── clustering.py             # K-Means, DBSCAN, Hierarchical, GMM
│   └── report_generator.py       # Embedded-image HTML report
├── outputs/                      # All plots, models, CSVs, and report
├── main.py                       # Single entry point — runs everything
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
```bash
python main.py
```

This will:
1. Load and preprocess `data/Country-data.csv`
2. Generate EDA visualizations
3. Train & evaluate 5 classifiers
4. Train & tune 6 ensemble models (with GridSearchCV)
5. Segment countries with 4 clustering algorithms
6. Save an HTML report to `outputs/report.html`

---

## 📊 Dataset

| Feature | Description |
|---|---|
| child_mort | Child mortality (under-5) per 1,000 births |
| exports | Exports as % of GDP per capita |
| health | Health spending as % of GDP per capita |
| imports | Imports as % of GDP per capita |
| income | Net income per person |
| inflation | Annual inflation rate (%) |
| life_expec | Life expectancy at birth |
| total_fer | Total fertility rate |
| gdpp | GDP per capita |

**Engineered target:** `is_developed` — binary flag derived from GDP, life expectancy, and child mortality thresholds.

---

## 🤖 Models

### Classification
| Model | Notes |
|---|---|
| Logistic Regression | Baseline linear model |
| Decision Tree | Interpretable tree (max_depth=5) |
| SVM (RBF) | Non-linear boundary with probability calibration |
| K-Nearest Neighbours | Instance-based learning |
| Gaussian Naive Bayes | Probabilistic baseline |

### Ensemble Learning
| Model | Notes |
|---|---|
| Random Forest | Bagging; GridSearch-tuned |
| XGBoost | Gradient boosting; GridSearch-tuned |
| Gradient Boosting | sklearn native |
| AdaBoost | Adaptive boosting |
| Voting Classifier | Soft voting (RF + XGB + GB) |
| Stacking Classifier | RF + XGB + GB → LogReg meta-learner |

### Clustering
| Algorithm | Notes |
|---|---|
| K-Means | Elbow + silhouette optimal-K selection |
| DBSCAN | Density-based; handles noise |
| Hierarchical | Ward linkage; dendrogram |
| Gaussian Mixture | Probabilistic soft assignment |

---

## 📈 Outputs

| File | Description |
|---|---|
| `outputs/report.html` | Full interactive HTML report |
| `outputs/best_classifier.pkl` | Best single classifier (joblib) |
| `outputs/best_ensemble.pkl` | Best ensemble model (joblib) |
| `outputs/classification_results.csv` | Classifier metrics table |
| `outputs/ensemble_results.csv` | Ensemble metrics table |
| `outputs/clustering_results.csv` | Cluster quality metrics |
| `outputs/cluster_profiles.csv` | Per-cluster country profiles |
| `outputs/*.png` | 15+ plots (distributions, ROC, confusion, clusters, …) |

---

## 🔧 Requirements

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
xgboost>=1.7.0
matplotlib>=3.6.0
seaborn>=0.12.0
scipy>=1.10.0
joblib>=1.2.0
```

---

## 📄 License
MIT
