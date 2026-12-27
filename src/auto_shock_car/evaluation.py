"""Event-level inference and target-reframing metrics.

Rows from the same shock are dependent. Bootstrap and sign tests therefore
resample/test at shock level, never pooled firm-row level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon


def prediction_metrics(y_true: np.ndarray, y_pred: np.ndarray, *, top_k: int = 10) -> dict[str, float | None]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return {}
    err = y_true - y_pred
    rho = None
    if len(y_true) >= 3 and not np.allclose(y_true, y_true[0]) and not np.allclose(y_pred, y_pred[0]):
        value, _ = spearmanr(y_true, y_pred)
        rho = float(value) if np.isfinite(value) else None
    k = max(1, min(top_k, len(y_true)))
    predicted_downside = set(np.argsort(y_pred)[:k])
    actual_downside = set(np.argsort(y_true)[:k])
    downside = y_true < 0
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "spearman": rho,
        "sign_accuracy": float(np.mean(np.sign(y_true) == np.sign(y_pred))),
        "downside_topk_precision": float(len(predicted_downside & actual_downside) / k),
        "downside_mae": float(np.mean(np.abs(err[downside]))) if downside.any() else None,
        "pinball_10": float(np.mean(np.maximum(0.1 * err, -0.9 * err))),
        "pinball_50": float(np.mean(np.maximum(0.5 * err, -0.5 * err))),
        "pinball_90": float(np.mean(np.maximum(0.9 * err, -0.1 * err))),
    }


def per_event_metrics(frame: pd.DataFrame, prediction: str, target: str) -> pd.DataFrame:
    rows = []
    for shock_id, group in frame.groupby("shock_id"):
        rows.append(
            {
                "shock_id": shock_id,
                "n": len(group),
                **prediction_metrics(group[target].to_numpy(), group[prediction].to_numpy()),
            }
        )
    return pd.DataFrame(rows)


def event_bootstrap_mae_difference(
    frame: pd.DataFrame,
    *,
    prediction: str,
    baseline: str,
    target: str,
    n_boot: int = 2000,
    seed: int = 7,
) -> dict[str, float | int | None]:
    """Bootstrap shocks; negative difference means prediction beats baseline."""
    events = sorted(frame["shock_id"].dropna().unique())
    if not events:
        return {"n_events": 0, "mean_difference": None, "ci_low": None, "ci_high": None}
    per_event = []
    for shock_id in events:
        group = frame.loc[frame["shock_id"] == shock_id]
        per_event.append(
            np.mean(np.abs(group[target] - group[prediction])) - np.mean(np.abs(group[target] - group[baseline]))
        )
    values = np.asarray(per_event, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return {
        "n_events": len(events),
        "mean_difference": float(values.mean()),
        "median_difference": float(np.median(values)),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "prob_better": float(np.mean(draws < 0)),
    }


def event_sign_rank_tests(
    frame: pd.DataFrame, *, prediction: str, baseline: str, target: str
) -> dict[str, float | int | None]:
    differences = []
    for _, group in frame.groupby("shock_id"):
        differences.append(
            np.mean(np.abs(group[target] - group[prediction])) - np.mean(np.abs(group[target] - group[baseline]))
        )
    values = np.asarray(differences, dtype=float)
    nonzero = values[values != 0]
    wins = int(np.sum(values < 0))
    sign_p = float(binomtest(wins, len(nonzero), 0.5).pvalue) if len(nonzero) else None
    wilcoxon_p = None
    if len(nonzero) >= 3:
        try:
            wilcoxon_p = float(wilcoxon(nonzero).pvalue)
        except ValueError:
            wilcoxon_p = None
    return {
        "n_events": len(values),
        "wins": wins,
        "losses": int(np.sum(values > 0)),
        "sign_test_p": sign_p,
        "wilcoxon_p": wilcoxon_p,
    }


def placebo_summary(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in ("placebo_car_m20_m15", "placebo_car_m10_m5", "car_0_5"):
        if column not in panel:
            continue
        values = pd.to_numeric(panel[column], errors="coerce").dropna()
        rows.append(
            {
                "window": column,
                "n": len(values),
                "mean": float(values.mean()) if len(values) else None,
                "median": float(values.median()) if len(values) else None,
                "mean_abs": float(values.abs().mean()) if len(values) else None,
            }
        )
    return pd.DataFrame(rows)


def optimal_shrinkage(y_true: np.ndarray, y_pred: np.ndarray, center: float = 0.0) -> float:
    """Least-squares shrinkage of predictions toward center, clipped to [0,1]."""
    x = np.asarray(y_pred, dtype=float) - center
    y = np.asarray(y_true, dtype=float) - center
    denom = float(np.dot(x, x))
    if denom == 0:
        return 0.0
    return float(np.clip(np.dot(x, y) / denom, 0.0, 1.0))
