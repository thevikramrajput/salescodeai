"""
Feature selection pipeline:
  Variance Threshold -> Correlation Filter -> Mutual Information -> LightGBM Importance -> Top-K
"""

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from lightgbm import LGBMClassifier


class FeatureSelector:
    def __init__(
        self,
        variance_threshold: float = 0.01,
        correlation_threshold: float = 0.95,
        n_features: int = 25,
        random_state: int = 42,
    ):
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.n_features = n_features
        self.random_state = random_state
        self.selected_indices_ = None
        self.selected_names_ = None
        self.selection_report_ = None

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list) -> "FeatureSelector":
        n_samples, n_features_total = X.shape
        feature_names = list(feature_names)
        alive = np.ones(n_features_total, dtype=bool)

        variances = np.var(X, axis=0)
        var_mask = variances > self.variance_threshold
        alive &= var_mask
        n_after_var = alive.sum()

        alive_indices = np.where(alive)[0]
        if len(alive_indices) > 1:
            corr_matrix = np.abs(np.corrcoef(X[:, alive_indices].T))
            np.fill_diagonal(corr_matrix, 0)
            to_drop = set()
            for i in range(len(alive_indices)):
                if i in to_drop:
                    continue
                for j in range(i + 1, len(alive_indices)):
                    if j in to_drop:
                        continue
                    if corr_matrix[i, j] > self.correlation_threshold:
                        to_drop.add(j)
            for idx in to_drop:
                alive[alive_indices[idx]] = False
        n_after_corr = alive.sum()

        alive_indices = np.where(alive)[0]
        mi_scores = np.zeros(n_features_total)
        if len(alive_indices) > 0:
            mi = mutual_info_classif(
                X[:, alive_indices], y, random_state=self.random_state, n_neighbors=5
            )
            for i, idx in enumerate(alive_indices):
                mi_scores[idx] = mi[i]

        lgbm = LGBMClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            verbose=-1, random_state=self.random_state, n_jobs=-1,
        )
        if len(alive_indices) > 0:
            lgbm.fit(X[:, alive_indices], y)
            importances = np.zeros(n_features_total)
            for i, idx in enumerate(alive_indices):
                importances[idx] = lgbm.feature_importances_[i]
        else:
            importances = np.zeros(n_features_total)

        combined_rank = np.zeros(n_features_total)
        for scores in [mi_scores, importances]:
            s = scores.copy()
            s_max = s.max()
            if s_max > 0:
                s /= s_max
            combined_rank += s

        combined_rank[~alive] = -1
        n_select = min(self.n_features, alive.sum())
        top_indices = np.argsort(combined_rank)[-n_select:][::-1]

        self.selected_indices_ = sorted(top_indices.tolist())
        self.selected_names_ = [feature_names[i] for i in self.selected_indices_]

        self.selection_report_ = {
            "total_features": n_features_total,
            "after_variance": int(n_after_var),
            "after_correlation": int(n_after_corr),
            "final_selected": len(self.selected_indices_),
            "selected_features": self.selected_names_,
            "mi_scores": {feature_names[i]: float(mi_scores[i]) for i in self.selected_indices_},
            "lgbm_importances": {feature_names[i]: float(importances[i]) for i in self.selected_indices_},
        }

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.selected_indices_ is None:
            raise RuntimeError("FeatureSelector not fitted. Call fit() first.")
        return X[:, self.selected_indices_]

    def fit_transform(self, X: np.ndarray, y: np.ndarray, feature_names: list) -> np.ndarray:
        self.fit(X, y, feature_names)
        return self.transform(X)

    def print_report(self):
        if self.selection_report_ is None:
            print("No report available. Call fit() first.")
            return
        r = self.selection_report_
        print(f"\nFeature Selection Report")
        print(f"{'-' * 50}")
        print(f"Total features:        {r['total_features']}")
        print(f"After variance filter: {r['after_variance']}")
        print(f"After correlation:     {r['after_correlation']}")
        print(f"Final selected:        {r['final_selected']}")
        print(f"\nSelected features:")
        for name in r["selected_features"]:
            mi = r["mi_scores"].get(name, 0)
            imp = r["lgbm_importances"].get(name, 0)
            print(f"  {name:25s}  MI={mi:.4f}  LGB_imp={imp:.0f}")
