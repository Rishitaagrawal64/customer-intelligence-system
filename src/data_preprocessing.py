"""
Data Preprocessing Module
Customer Intelligence System
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Handles all data preprocessing steps for the Customer Intelligence System."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.minmax_scaler = MinMaxScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.label_encoder = LabelEncoder()
        self.feature_columns = []
        self.target_column = None
        self.country_col = 'country'

    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load raw CSV data."""
        df = pd.read_csv(filepath)
        print(f"[INFO] Data loaded: {df.shape[0]} rows × {df.shape[1]} columns")
        return df

    def explore_data(self, df: pd.DataFrame) -> dict:
        """Generate basic exploratory statistics."""
        stats = {
            'shape': df.shape,
            'dtypes': df.dtypes.to_dict(),
            'missing': df.isnull().sum().to_dict(),
            'missing_pct': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
            'describe': df.describe().to_dict(),
            'duplicates': df.duplicated().sum()
        }
        print("\n========== DATA EXPLORATION ==========")
        print(f"Shape         : {stats['shape']}")
        print(f"Duplicates    : {stats['duplicates']}")
        print(f"Missing values:\n{pd.Series(stats['missing'])}")
        print("=======================================\n")
        return stats

    def create_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer a binary target: 'developed' vs 'developing' country
        using GDP per capita, life expectancy, and child mortality.
        """
        df = df.copy()

        gdpp_thresh = df['gdpp'].quantile(0.5)
        life_thresh = df['life_expec'].quantile(0.5)
        mort_thresh = df['child_mort'].quantile(0.5)

        df['development_score'] = (
            (df['gdpp'] >= gdpp_thresh).astype(int) +
            (df['life_expec'] >= life_thresh).astype(int) +
            (df['child_mort'] <= mort_thresh).astype(int)
        )
        df['is_developed'] = (df['development_score'] >= 2).astype(int)

        print(f"[INFO] Target created — Developed: {df['is_developed'].sum()} | "
              f"Developing: {(df['is_developed'] == 0).sum()}")
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create domain-specific engineered features."""
        df = df.copy()

        df['trade_balance'] = df['exports'] - df['imports']
        df['health_gdp_ratio'] = df['health'] / (df['gdpp'] + 1)
        df['income_per_child'] = df['income'] / (df['total_fer'] + 1)
        df['economic_stability'] = df['gdpp'] / (df['inflation'].abs() + 1)
        df['social_index'] = (
            (df['life_expec'] / df['life_expec'].max()) -
            (df['child_mort'] / df['child_mort'].max()) +
            (df['income'] / df['income'].max())
        ) / 3

        print("[INFO] Feature engineering complete — 5 new features added.")
        return df

    def preprocess(self, df: pd.DataFrame, fit: bool = True) -> tuple:
        """
        Full preprocessing pipeline.
        Returns (X_scaled, y, feature_names, df_clean).
        """
        df = self.create_target_variable(df)
        df = self.engineer_features(df)

        drop_cols = [self.country_col, 'is_developed', 'development_score']
        self.feature_columns = [c for c in df.columns if c not in drop_cols]
        self.target_column = 'is_developed'

        X = df[self.feature_columns].copy()
        y = df[self.target_column].copy()

        # Impute
        if fit:
            X_imputed = self.imputer.fit_transform(X)
            X_scaled = self.scaler.fit_transform(X_imputed)
        else:
            X_imputed = self.imputer.transform(X)
            X_scaled = self.scaler.transform(X_imputed)

        print(f"[INFO] Preprocessing done — X: {X_scaled.shape}, y: {y.shape}")
        return X_scaled, y.values, self.feature_columns, df

    def get_clustering_features(self, df: pd.DataFrame) -> np.ndarray:
        """Return MinMax-scaled features for clustering."""
        df = self.engineer_features(df)
        drop_cols = [self.country_col]
        extra = [c for c in ['is_developed', 'development_score'] if c in df.columns]
        drop_cols += extra

        feats = [c for c in df.columns if c not in drop_cols]
        X = df[feats].copy()

        X_imputed = self.imputer.transform(X) if hasattr(self.imputer, 'statistics_') \
            else self.imputer.fit_transform(X)

        return self.minmax_scaler.fit_transform(X_imputed), feats
