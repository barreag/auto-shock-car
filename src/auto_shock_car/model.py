"""Event-grouped Ridge / HistGradientBoosting baselines versus hop distance."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from auto_shock_car.evaluation import optimal_shrinkage, prediction_metrics
from auto_shock_car.features import MODEL_FEATURE_COLUMNS as FEATURE_COLUMNS
from auto_shock_car.schemas import ModelEvalResult

HOP_FEATURES = ["reachable_flag", "hop_distance_capped", "inverse_hop_distance"]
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
    metrics = prediction_metrics(y_true, y_pred)
    return float(metrics["mae"] or 0.0), float(metrics["rmse"] or 0.0), metrics["spearman"]  # type: ignore[return-value]


def make_ridge(alpha: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def make_boosting(
    *,
    feature_columns: list[str] | None = None,
    loss: str = "squared_error",
    quantile: float | None = None,
    max_depth: int = 3,
    learning_rate: float = 0.08,
) -> HistGradientBoostingRegressor:
    # Expected CAR sign: exposure/proximity/HHI more negative; redundancy and
    # substitutability/inventory less negative; hop distance less negative.
    negative = {
        "reachable_flag",
        "inverse_hop_distance",
        "upstream_hhi",
        "weighted_upstream_hhi",
        "sole_source_flag",
        "hq_country_match",
        "ownership_link_flag",
        "materiality_score",
        "shocked_supplier_exposure",
        "weighted_exposure_score",
        "direct_exposure_weight",
        "leverage_ratio",
        "revenue_exposure_share",
    }
    positive = {
        "hop_distance_capped",
        "num_disjoint_paths",
        "min_supplier_substitutability",
        "mean_inventory_buffer_days",
        "inventory_days",
        "signed_exposure_weight",
    }
    constraints = None
    if feature_columns:
        constraints = [-1 if name in negative else 1 if name in positive else 0 for name in feature_columns]
    kwargs = {}
    if loss == "quantile":
        kwargs["quantile"] = 0.5 if quantile is None else quantile
    return HistGradientBoostingRegressor(
        loss=loss,
        max_depth=max_depth,
        learning_rate=learning_rate,
        max_iter=120,
        min_samples_leaf=8,
        random_state=7,
        monotonic_cst=constraints,
        **kwargs,
    )


def make_elastic_net(alpha: float = 0.01, l1_ratio: float = 0.2) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=7, max_iter=5000)),
        ]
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
    metrics = prediction_metrics(y_true, y_pred)
    results.append(
        ModelEvalResult(
            model_name=model_name,
            split=split,
            shock_id=None,
            target=target,
            n=int(len(work)),
            mae=float(metrics["mae"] or 0.0),
            rmse=float(metrics["rmse"] or 0.0),
            spearman=metrics["spearman"],  # type: ignore[arg-type]
            sign_accuracy=metrics["sign_accuracy"],  # type: ignore[arg-type]
            downside_topk_precision=metrics["downside_topk_precision"],  # type: ignore[arg-type]
            downside_mae=metrics["downside_mae"],  # type: ignore[arg-type]
            pinball_loss=metrics["pinball_50"],  # type: ignore[arg-type]
        )
    )
    for shock_id, group in work.groupby("shock_id"):
        yt = group[target].to_numpy(dtype=float)
        yp = group["_pred"].to_numpy(dtype=float)
        metrics_e = prediction_metrics(yt, yp)
        results.append(
            ModelEvalResult(
                model_name=model_name,
                split=split,
                shock_id=str(shock_id),
                target=target,
                n=int(len(group)),
                mae=float(metrics_e["mae"] or 0.0),
                rmse=float(metrics_e["rmse"] or 0.0),
                spearman=metrics_e["spearman"],  # type: ignore[arg-type]
                sign_accuracy=metrics_e["sign_accuracy"],  # type: ignore[arg-type]
                downside_topk_precision=metrics_e["downside_topk_precision"],  # type: ignore[arg-type]
                downside_mae=metrics_e["downside_mae"],  # type: ignore[arg-type]
                pinball_loss=metrics_e["pinball_50"],  # type: ignore[arg-type]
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
    required = {"shock_id", "split", target, *features, *HOP_FEATURES}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"Panel missing columns: {sorted(missing)}")

    splits = chronological_split(panel)
    train = _finite_frame(splits["train"], [*features, target, *HOP_FEATURES])
    if train.empty:
        raise ValueError("Training split is empty")

    selected = select_hyperparameters_loeo(train, target=target, feature_columns=features)
    models: dict[str, Any] = {
        "hop_distance": make_hop_baseline(),
        "ridge": make_ridge(alpha=float(selected.get("ridge_alpha", 1.0))),
        "elastic_net": make_elastic_net(alpha=float(selected.get("elastic_alpha", 0.01))),
        "hist_gradient_boosting": make_boosting(feature_columns=features),
        "quantile_boosting_10": make_boosting(feature_columns=features, loss="quantile", quantile=0.1),
        "quantile_boosting_50": make_boosting(feature_columns=features, loss="quantile", quantile=0.5),
        "quantile_boosting_90": make_boosting(feature_columns=features, loss="quantile", quantile=0.9),
    }
    fitted: dict[str, Any] = {}
    x_train_full, y_train = _xy(train, features, target)
    x_train_hop, _ = _xy(train, HOP_FEATURES, target)

    fitted["hop_distance"] = models["hop_distance"].fit(x_train_hop, y_train)
    for name in (
        "ridge",
        "elastic_net",
        "hist_gradient_boosting",
        "quantile_boosting_10",
        "quantile_boosting_50",
        "quantile_boosting_90",
    ):
        fitted[name] = models[name].fit(x_train_full, y_train)
    fitted["selected_hyperparameters"] = selected
    train_ridge_pred = fitted["ridge"].predict(x_train_full)
    fitted["ridge_shrinkage_to_zero"] = optimal_shrinkage(y_train, train_ridge_pred, 0.0)
    fitted["ridge_shrinkage_to_median"] = optimal_shrinkage(y_train, train_ridge_pred, float(np.median(y_train)))

    rows: list[dict] = []
    for split_name in ("train", "val", "test"):
        fold = _finite_frame(splits[split_name], [*features, target, *HOP_FEATURES])
        if fold.empty:
            continue
        x_full, _ = _xy(fold, features, target)
        x_hop, _ = _xy(fold, HOP_FEATURES, target)
        preds = {
            "zero": np.zeros(len(fold), dtype=float),
            "train_mean": np.full(len(fold), float(np.mean(y_train)), dtype=float),
            "train_median": np.full(len(fold), float(np.median(y_train)), dtype=float),
            "hop_distance": fitted["hop_distance"].predict(x_hop),
            "ridge": fitted["ridge"].predict(x_full),
            "elastic_net": fitted["elastic_net"].predict(x_full),
            "hist_gradient_boosting": fitted["hist_gradient_boosting"].predict(x_full),
            "quantile_boosting_10": fitted["quantile_boosting_10"].predict(x_full),
            "quantile_boosting_50": fitted["quantile_boosting_50"].predict(x_full),
            "quantile_boosting_90": fitted["quantile_boosting_90"].predict(x_full),
        }
        ridge_pred = preds["ridge"]
        preds["ridge_shrunk_zero"] = float(fitted["ridge_shrinkage_to_zero"]) * ridge_pred
        median = float(np.median(y_train))
        preds["ridge_shrunk_median"] = median + float(fitted["ridge_shrinkage_to_median"]) * (ridge_pred - median)
        aligned = fold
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


def select_hyperparameters_loeo(
    panel: pd.DataFrame,
    *,
    target: str = TARGET_DEFAULT,
    feature_columns: list[str] | None = None,
) -> dict[str, float]:
    """Select ridge/elastic alpha by leave-one-event-out MAE on train events."""
    features = feature_columns or FEATURE_COLUMNS
    train = panel.loc[panel["split"] == "train"] if "split" in panel else panel
    events = sorted(train["shock_id"].dropna().unique())
    if len(events) < 3:
        return {"ridge_alpha": 1.0, "elastic_alpha": 0.01}
    candidates = {
        "ridge_alpha": [0.1, 1.0, 10.0, 100.0],
        "elastic_alpha": [0.001, 0.01, 0.1],
    }
    selected: dict[str, float] = {}
    for key, alphas in candidates.items():
        scores: dict[float, list[float]] = {alpha: [] for alpha in alphas}
        for shock_id in events:
            fit_df = _finite_frame(train.loc[train["shock_id"] != shock_id], [*features, target])
            hold = _finite_frame(train.loc[train["shock_id"] == shock_id], [*features, target])
            if fit_df.empty or hold.empty:
                continue
            for alpha in alphas:
                model = make_ridge(alpha) if key == "ridge_alpha" else make_elastic_net(alpha)
                model.fit(fit_df[features], fit_df[target])
                pred = model.predict(hold[features])
                scores[alpha].append(float(np.mean(np.abs(hold[target].to_numpy() - pred))))
        selected[key] = min(alphas, key=lambda alpha: np.mean(scores[alpha]) if scores[alpha] else np.inf)
    return selected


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
