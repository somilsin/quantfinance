"""Out-of-sample attribution and regime-sliced score diagnostics."""
import numpy as np
import pandas as pd

from .features import forward_returns
from .validation import daily_metrics


def tree_attributions(model, features, names):
    import shap

    values = np.asarray(shap.TreeExplainer(model).shap_values(features))
    return pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})


def volatility_regimes(returns, folds, lookback):
    market = pd.Series(returns.mean(axis=1))
    volatility = market.rolling(lookback).std().to_numpy()
    return np.concatenate([
        np.where(volatility[fold.test] >= np.median(volatility[fold.train]), "high", "low")
        for fold in folds
    ])


def regime_decay(predictions, days, returns, regimes, horizons):
    rows = []
    for name, scores in predictions.items():
        for horizon in horizons:
            outcomes = forward_returns(returns, horizon)[days]
            ic, rank_ic, _ = daily_metrics(scores, outcomes)
            for regime in ("high", "low"):
                select = (regimes == regime) & np.isfinite(ic) & np.isfinite(rank_ic)
                count = np.count_nonzero(select)
                rows.append({
                    "model": name, "horizon": horizon, "regime": regime, "days": count,
                    "ic": ic[select].mean() if count else np.nan,
                    "rank_ic": rank_ic[select].mean() if count else np.nan,
                })
    return pd.DataFrame(rows)
