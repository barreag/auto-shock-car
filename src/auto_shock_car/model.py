"""Event-grouped Ridge / HistGradientBoosting baselines versus hop distance."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from auto_shock_car.features import FEATURE_COLUMNS
from auto_shock_car.schemas import ModelEvalResult

HOP_FEATURES = ["hop_distance"]
TARGET_DEFAULT = "car_0_5"


def _finite_frame(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = frame.copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=list(columns))
    return out


def _spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    if len(y_true) < 3:
        return None
    if np.allclose(y_true, y_true[0]) or np.allclose(y_pred, y_pred[0]):
        return None
    corr, _ = spearmanr(y_true, y_pred)
    if corr is None or not np.isfinite(corr):
        return None
    return float(corr)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float | None]:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    return mae, rmse, _spearman(y_true, y_pred)


def make_ridge() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]
    )


def make_boosting() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.08,
        max_iter=120,
        min_samples_leaf=8,
        random_state=7,
    )


def make_hop_baseline() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=0.5)),
        ]
    )


def _xy(frame: pd.DataFrame, features: list[str], target: str) -> tuple[np.ndarray, np.ndarray]:
    clean = _finite_frame(frame, [*features, target])
    return clean[features].to_numpy(dtype=float), clean[target].to_numpy(dtype=float)


def evaluate_predictions(
    frame: pd.DataFrame,
    y_pred: np.ndarray,
    *,
    model_name: str,
    split: str,
    target: str,
) -> list[ModelEvalResult]:
    results: list[ModelEvalResult] = []
    work = frame.copy()
    work = work.iloc[: len(y_pred)].copy()
    work["_pred"] = y_pred
    y_true = work[target].to_numpy(dtype=float)
    mae, rmse, rho = _metrics(y_true, y_pred)
    results.append(
        ModelEvalResult(
            model_name=model_name,
            split=split,
            shock_id=None,
            target=target,
            n=int(len(work)),
            mae=mae,
            rmse=rmse,
            spearman=rho,
        )
    )
    for shock_id, group in work.groupby("shock_id"):
        yt = group[target].to_numpy(dtype=float)
        yp = group["_pred"].to_numpy(dtype=float)
        mae_e, rmse_e, rho_e = _metrics(yt, yp)
        results.append(
            ModelEvalResult(
                model_name=model_name,
                split=split,
                shock_id=str(shock_id),
                target=target,
                n=int(len(group)),
                mae=mae_e,
                rmse=rmse_e,
                spearman=rho_e,
            )
        )
    return results


def chronological_split(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Keep every firm from the same shock inside one fold."""
    splits = {}
    for name in ("train", "val", "test"):
        splits[name] = panel.loc[panel["split"] == name].copy()
    # Guard: a shock id must not appear in more than one split.
    shock_splits = panel.groupby("shock_id")["split"].nunique()
    leaked = shock_splits[shock_splits > 1]
    if not leaked.empty:
        raise ValueError(f"Event leakage across splits: {list(leaked.index)}")
    return splits


def train_and_evaluate(
    panel: pd.DataFrame,
    *,
    target: str = TARGET_DEFAULT,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    features = feature_columns or FEATURE_COLUMNS
    required = {"shock_id", "split", target, *features, "hop_distance"}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"Panel missing columns: {sorted(missing)}")

    splits = chronological_split(panel)
    train = _finite_frame(splits["train"], [*features, target, "hop_distance"])
    if train.empty:
        raise ValueError("Training split is empty")

    models: dict[str, object] = {
        "hop_distance": make_hop_baseline(),
        "ridge": make_ridge(),
        "hist_gradient_boosting": make_boosting(),
    }
    fitted: dict[str, object] = {}
    x_train_full, y_train = _xy(train, features, target)
    x_train_hop, _ = _xy(train, HOP_FEATURES, target)

    fitted["hop_distance"] = models["hop_distance"].fit(x_train_hop, y_train)
    fitted["ridge"] = models["ridge"].fit(x_train_full, y_train)
    fitted["hist_gradient_boosting"] = models["hist_gradient_boosting"].fit(x_train_full, y_train)

    rows: list[dict] = []
    for split_name in ("train", "val", "test"):
        fold = _finite_frame(splits[split_name], [*features, target, "hop_distance"])
        if fold.empty:
            continue
        x_full, _ = _xy(fold, features, target)
        x_hop, _ = _xy(fold, HOP_FEATURES, target)
        preds = {
            "hop_distance": fitted["hop_distance"].predict(x_hop),
            "ridge": fitted["ridge"].predict(x_full),
            "hist_gradient_boosting": fitted["hist_gradient_boosting"].predict(x_full),
        }
        # Align fold rows to the finite subset used for prediction.
        aligned = _finite_frame(fold, [*features, target])
        for model_name, y_pred in preds.items():
            for result in evaluate_predictions(
                aligned,
                np.asarray(y_pred, dtype=float),
                model_name=model_name,
                split=split_name,
                target=target,
            ):
                rows.append(result.model_dump())
    return pd.DataFrame(rows), fitted


def leave_one_event_out_mae(
    panel: pd.DataFrame,
    *,
    target: str = TARGET_DEFAULT,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Hyperparameter check that never mixes firms from the held-out shock."""
    features = feature_columns or FEATURE_COLUMNS
    train = panel.loc[panel["split"] == "train"].copy()
    rows = []
    for shock_id in sorted(train["shock_id"].unique()):
        fit_df = train.loc[train["shock_id"] != shock_id]
        hold = train.loc[train["shock_id"] == shock_id]
        fit_df = _finite_frame(fit_df, [*features, target])
        hold = _finite_frame(hold, [*features, target])
        if fit_df.empty or hold.empty:
            continue
        model = make_ridge()
        model.fit(fit_df[features], fit_df[target])
        pred = model.predict(hold[features])
        mae, rmse, rho = _metrics(hold[target].to_numpy(dtype=float), pred)
        rows.append(
            {
                "shock_id": shock_id,
                "n": int(len(hold)),
                "mae": mae,
                "rmse": rmse,
                "spearman": rho,
            }
        )
    return pd.DataFrame(rows)
