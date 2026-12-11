"""Fold-local Ridge and LightGBM baselines."""
import numpy as np


class Ridge:
    def __init__(self, penalty):
        if penalty <= 0:
            raise ValueError("Ridge penalty must be positive.")
        self.penalty = penalty

    def fit(self, features, outcomes):
        self.mean = features.mean(axis=0)
        self.std = np.maximum(features.std(axis=0), 1e-12)
        standardized = (features - self.mean) / self.std
        self.intercept = outcomes.mean()
        gram = standardized.T @ standardized
        self.coef = np.linalg.solve(
            gram + self.penalty * np.eye(gram.shape[0]),
            standardized.T @ (outcomes - self.intercept),
        )
        return self

    def predict(self, features):
        return (features - self.mean) / self.std @ self.coef + self.intercept


def lightgbm_regressor(seed):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        n_estimators=120, learning_rate=0.04, num_leaves=15,
        min_child_samples=35, reg_lambda=1.0, n_jobs=1,
        random_state=seed, deterministic=True, force_col_wise=True, verbosity=-1,
    )
