import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import polars as pl
import yaml

from m5_forecasting.models.calibration import apply_cqr_offsets, fit_cqr_offsets


@dataclass(frozen=True)
class FoldSplit:
    fold: int
    train_start: date | None
    train_end: date
    val_start: date
    val_end: date


def load_config(config_path: Path) -> dict:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_rolling_splits(
    max_date: date,
    *,
    test_days: int,
    n_folds: int,
    val_days: int,
    step_days: int,
    lead_time_days: int = 1,
    train_days: int | None = None,
) -> tuple[list[FoldSplit], date, date]:
    """Generate purged rolling-origin CV splits and a quarantined lockbox window.

    Purges (lead_time_days - 1) days before every validation/lockbox boundary so a
    training row's cumulative [t, t + L - 1] target never overlaps validation dates.
    """
    if step_days < val_days:
        raise ValueError(
            f"step_days ({step_days}) must be >= val_days ({val_days}) "
            "to prevent overlapping validation folds."
        )
    if lead_time_days < 1:
        raise ValueError(f"lead_time_days must be >= 1, got {lead_time_days}.")

    lockbox_end = max_date
    lockbox_start = max_date - timedelta(days=test_days - 1)
    latest_val_end = lockbox_start - timedelta(days=lead_time_days)

    folds: list[FoldSplit] = []
    for i in range(n_folds):
        val_end = latest_val_end - timedelta(days=i * step_days)
        val_start = val_end - timedelta(days=val_days - 1)
        train_end = val_start - timedelta(days=lead_time_days)
        train_start = (
            train_end - timedelta(days=train_days - 1) if train_days is not None else None
        )
        folds.append(
            FoldSplit(
                fold=n_folds - i,
                train_start=train_start,
                train_end=train_end,
                val_start=val_start,
                val_end=val_end,
            )
        )

    folds.reverse()
    return folds, lockbox_start, lockbox_end


def filter_date_window(
    df: pl.DataFrame, start: date | None, end: date
) -> pl.DataFrame:
    """Filter DataFrame rows to [start, end] inclusive."""
    cond = pl.col("date") <= end
    if start is not None:
        cond = cond & (pl.col("date") >= start)
    return df.filter(cond)


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, WAPE, and Bias for point forecasts."""
    errors = y_pred - y_true
    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))
    total_actual = float(np.sum(y_true))
    wape = float(np.sum(np.abs(errors)) / total_actual) if total_actual > 0 else 0.0
    bias = float(np.sum(errors) / total_actual) if total_actual > 0 else 0.0
    return {"rmse": rmse, "mae": mae, "wape": wape, "bias": bias}


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """Compute mean pinball (quantile) loss for quantile level alpha."""
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def empirical_coverage(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute fraction of actuals at or below the predicted quantile."""
    return float(np.mean(y_true <= y_pred))


def enforce_non_crossing(preds_matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Ensure quantile columns are monotonically non-decreasing; return crossing rate."""
    if preds_matrix.shape[1] < 2:
        return preds_matrix, 0.0
    crossings = np.any(np.diff(preds_matrix, axis=1) < 0.0, axis=1)
    crossing_rate = float(np.mean(crossings))
    fixed = np.maximum.accumulate(preds_matrix, axis=1)
    return fixed, crossing_rate


def _quantile_tag(alpha: float) -> str:
    return f"p{int(round(alpha * 100))}"


def _evaluate_quantiles(
    y_true: np.ndarray,
    raw_preds: dict[float, np.ndarray],
    quantiles: list[float],
) -> tuple[dict[float, np.ndarray], dict[str, float]]:
    """Enforce non-crossing and compute per-quantile pinball loss and coverage."""
    matrix = np.column_stack([raw_preds[q] for q in quantiles])
    fixed_matrix, crossing_rate = enforce_non_crossing(matrix)

    fixed_preds: dict[float, np.ndarray] = {}
    metrics: dict[str, float] = {"crossing_rate": crossing_rate}
    losses: list[float] = []

    for idx, q in enumerate(quantiles):
        tag = _quantile_tag(q)
        preds_q = fixed_matrix[:, idx]
        fixed_preds[q] = preds_q
        loss_q = pinball_loss(y_true, preds_q, q)
        cov_q = empirical_coverage(y_true, preds_q)
        metrics[f"pinball_{tag}"] = loss_q
        metrics[f"coverage_{tag}"] = cov_q
        losses.append(loss_q)

    metrics["mean_pinball"] = float(np.mean(losses))
    return fixed_preds, metrics


def train_model(config_path: Path = Path("configs/base.yaml")) -> Path | None:
    """Run purged Rolling-Origin CV and optional lockbox refit for Tweedie + Quantiles."""
    cfg = load_config(config_path)
    processed_dir = Path(cfg["paths"]["processed_dir"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    models_dir = artifacts_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = cfg["training"]
    cv_cfg = train_cfg["cv"]
    lead_time_days: int = train_cfg["lead_time_days"]
    quantiles: list[float] = sorted(train_cfg["quantiles"])
    feature_cols: list[str] = train_cfg["feature_cols"]
    cat_cols: list[str] = train_cfg["categorical_cols"]
    train_days: int | None = train_cfg.get("train_days")
    base_params: dict = train_cfg["lgbm_base_params"]
    tweedie_power: float = train_cfg["tweedie_variance_power"]

    # 1. Load features and cast categoricals once so codes match across all folds
    df = pl.read_parquet(processed_dir / "features.parquet").with_columns(
        [pl.col(c).cast(pl.Categorical) for c in cat_cols]
    )
    max_date: date = df["date"].max()

    folds, lockbox_start, lockbox_end = generate_rolling_splits(
        max_date,
        test_days=train_cfg["test_days"],
        n_folds=cv_cfg["n_folds"],
        val_days=cv_cfg["val_days"],
        step_days=cv_cfg["step_days"],
        lead_time_days=lead_time_days,
        train_days=train_days,
    )

    preds_path: Path | None = None
    mlflow.set_experiment(train_cfg["experiment_name"])

    with mlflow.start_run():
        mlflow.log_params(base_params)
        mlflow.log_params(
            {
                "lead_time_days": lead_time_days,
                "quantiles": str(quantiles),
                "tweedie_variance_power": tweedie_power,
                "test_days": train_cfg["test_days"],
                "evaluate_lockbox": train_cfg["evaluate_lockbox"],
                "train_days": str(train_days),
                "n_folds": cv_cfg["n_folds"],
                "val_days": cv_cfg["val_days"],
                "step_days": cv_cfg["step_days"],
                "n_features": len(feature_cols),
            }
        )

        # 2. Run 4-fold Purged Rolling-Origin CV
        fold_metrics_list: list[dict[str, float]] = []
        best_iters: dict[str, list[int]] = {"mean": []}
        for q in quantiles:
            best_iters[_quantile_tag(q)] = []
        cal_data: dict | None = None

        for split in folds:
            train_df = filter_date_window(df, split.train_start, split.train_end)
            val_df = filter_date_window(df, split.val_start, split.val_end)

            X_train = train_df.select(feature_cols).to_pandas()
            y_train = train_df["target_sales"].to_numpy()
            X_val = val_df.select(feature_cols).to_pandas()
            y_val = val_df["target_sales"].to_numpy()

            # 2a. Tweedie point forecast (expected 7-day mean)
            tweedie_params = {
                **base_params,
                "objective": "tweedie",
                "tweedie_variance_power": tweedie_power,
            }
            mean_model = lgb.LGBMRegressor(**tweedie_params)
            mean_model.fit(
                X_train,
                y_train,
                eval_X=X_val,
                eval_y=y_val,
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
            mean_pred = np.clip(mean_model.predict(X_val), 0.0, None)
            point_metrics = compute_point_metrics(y_val, mean_pred)
            best_iters["mean"].append(int(mean_model.best_iteration_))

            # 2b. Quantile models (P50, P80, P90, P95)
            raw_q_preds: dict[float, np.ndarray] = {}
            for q in quantiles:
                q_params = {**base_params, "objective": "quantile", "alpha": q}
                q_model = lgb.LGBMRegressor(**q_params)
                q_model.fit(
                    X_train,
                    y_train,
                    eval_X=X_val,
                    eval_y=y_val,
                    callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
                )
                raw_q_preds[q] = np.clip(q_model.predict(X_val), 0.0, None)
                best_iters[_quantile_tag(q)].append(int(q_model.best_iteration_))

            fixed_q_preds, q_metrics = _evaluate_quantiles(y_val, raw_q_preds, quantiles)
            combined_metrics = {**point_metrics, **q_metrics}
            fold_metrics_list.append(combined_metrics)

            cal_data = {
                "y_val": y_val,
                "pred_mean": mean_pred,
                "q_preds": fixed_q_preds,
            }

            for name, val in combined_metrics.items():
                mlflow.log_metric(f"fold_{split.fold}_{name}", val)

            cov_str = " | ".join(
                f"{_quantile_tag(q).upper()} cov: {q_metrics[f'coverage_{_quantile_tag(q)}']:.1%}"
                for q in quantiles
            )
            print(
                f"Fold {split.fold} (train <= {split.train_end} | "
                f"val {split.val_start}..{split.val_end}) -> "
                f"WAPE: {point_metrics['wape']:.2%} | "
                f"Pinball: {q_metrics['mean_pinball']:.4f} | {cov_str}"
            )

        # 3. Aggregate CV metrics (mean and std across folds)
        summary: dict[str, float] = {}
        for name in fold_metrics_list[0]:
            vals = [m[name] for m in fold_metrics_list]
            summary[f"cv_mean_{name}"] = float(np.mean(vals))
            summary[f"cv_std_{name}"] = float(np.std(vals))

        avg_iters = {
            key: max(1, int(round(float(np.mean(vals)))))
            for key, vals in best_iters.items()
        }
        for key, n_iter in avg_iters.items():
            summary[f"cv_avg_iter_{key}"] = float(n_iter)
        mlflow.log_metrics(summary)

        print(
            f"\nCV Summary ({len(folds)} folds) -> "
            f"WAPE: {summary['cv_mean_wape']:.2%} +/- {summary['cv_std_wape']:.2%} | "
            f"Mean Pinball: {summary['cv_mean_mean_pinball']:.4f} +/- "
            f"{summary['cv_std_mean_pinball']:.4f} | "
            f"P90 Cov: {summary.get('cv_mean_coverage_p90', 0.0):.1%}"
        )

        # 4. Optional Purged Lockbox Evaluation (fixed n_estimators, zero lockbox leakage)
        if train_cfg.get("evaluate_lockbox", False):
            refit_end = lockbox_start - timedelta(days=lead_time_days)
            refit_start = (
                refit_end - timedelta(days=train_days - 1) if train_days is not None else None
            )
            refit_df = filter_date_window(df, refit_start, refit_end)
            lockbox_df = filter_date_window(df, lockbox_start, lockbox_end)

            X_refit = refit_df.select(feature_cols).to_pandas()
            y_refit = refit_df["target_sales"].to_numpy()
            X_lockbox = lockbox_df.select(feature_cols).to_pandas()
            y_lockbox = lockbox_df["target_sales"].to_numpy()

            # Refit Tweedie mean model
            final_mean = lgb.LGBMRegressor(
                **{
                    **base_params,
                    "objective": "tweedie",
                    "tweedie_variance_power": tweedie_power,
                    "n_estimators": avg_iters["mean"],
                }
            )
            final_mean.fit(X_refit, y_refit)
            final_mean.booster_.save_model(str(models_dir / "model_mean.txt"))
            lockbox_mean_pred = np.clip(final_mean.predict(X_lockbox), 0.0, None)
            lockbox_point_metrics = compute_point_metrics(y_lockbox, lockbox_mean_pred)

            # Refit each quantile model
            raw_lockbox_q: dict[float, np.ndarray] = {}
            for q in quantiles:
                tag = _quantile_tag(q)
                final_q = lgb.LGBMRegressor(
                    **{
                        **base_params,
                        "objective": "quantile",
                        "alpha": q,
                        "n_estimators": avg_iters[tag],
                    }
                )
                final_q.fit(X_refit, y_refit)
                final_q.booster_.save_model(str(models_dir / f"model_{tag}.txt"))
                raw_lockbox_q[q] = np.clip(final_q.predict(X_lockbox), 0.0, None)

            fixed_lockbox_q, lockbox_q_metrics = _evaluate_quantiles(
                y_lockbox, raw_lockbox_q, quantiles
            )
            all_lockbox_metrics = {**lockbox_point_metrics, **lockbox_q_metrics}
            mlflow.log_metrics({f"lockbox_{k}": v for k, v in all_lockbox_metrics.items()})

            # Save unified lockbox predictions table for Milestone 5 simulator
            pred_cols = [
                "id",
                "item_id",
                "dept_id",
                "cat_id",
                "store_id",
                "state_id",
                "date",
                "sell_price",
                "sales",
                "target_sales",
            ]
            pred_series = [pl.Series("pred_mean", lockbox_mean_pred, dtype=pl.Float32)]
            for q in quantiles:
                tag = _quantile_tag(q)
                pred_series.append(
                    pl.Series(f"pred_{tag}", fixed_lockbox_q[q], dtype=pl.Float32)
                )

            # 4b. Optional One-Sided CQR calibration fitted on most recent CV fold
            cal_cfg = cfg.get("calibration", {})
            cal_mode = cal_cfg.get("mode", "scaled")
            cqr_cov_str: str | None = None
            if cal_cfg.get("enabled", False) and cal_data is not None:
                cqr_offsets = fit_cqr_offsets(
                    y_cal=cal_data["y_val"],
                    q_preds_cal=cal_data["q_preds"],
                    pred_mean_cal=cal_data["pred_mean"],
                    mode=cal_mode,
                )
                cqr_lockbox = apply_cqr_offsets(
                    q_preds=fixed_lockbox_q,
                    offsets=cqr_offsets,
                    pred_mean=lockbox_mean_pred,
                    mode=cal_mode,
                )
                for q in quantiles:
                    tag = _quantile_tag(q)
                    pred_series.append(
                        pl.Series(f"cqr_{tag}", cqr_lockbox[q], dtype=pl.Float32)
                    )
                    mlflow.log_metric(
                        f"lockbox_cqr_coverage_{tag}",
                        empirical_coverage(y_lockbox, cqr_lockbox[q]),
                    )

                offsets_path = artifacts_dir / "cqr_offsets.json"
                offsets_path.write_text(
                    json.dumps(
                        {
                            "mode": cal_mode,
                            "offsets": {str(k): v for k, v in cqr_offsets.items()},
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                cqr_cov_str = " | ".join(
                    f"{tag.upper()}: {empirical_coverage(y_lockbox, cqr_lockbox[q]):.1%}"
                    for q in quantiles
                    for tag in [_quantile_tag(q)]
                )

            lockbox_preds = lockbox_df.select(pred_cols).with_columns(pred_series)
            preds_path = artifacts_dir / "lockbox_predictions.parquet"
            lockbox_preds.write_parquet(preds_path)

            cov_str = " | ".join(
                f"{tag.upper()}: {lockbox_q_metrics[f'coverage_{tag}']:.1%}"
                for q in quantiles
                for tag in [_quantile_tag(q)]
            )
            print(
                f"Lockbox (train <= {refit_end} | test {lockbox_start}..{lockbox_end}) -> "
                f"WAPE: {lockbox_point_metrics['wape']:.2%} | "
                f"Bias: {lockbox_point_metrics['bias']:+.2%} | "
                f"Pinball: {lockbox_q_metrics['mean_pinball']:.4f} | "
                f"Crossings fixed: {lockbox_q_metrics['crossing_rate']:.2%}"
            )
            print(f"Lockbox Empirical Coverage -> {cov_str}")
            if cqr_cov_str is not None:
                print(f"Lockbox CQR ({cal_mode}) Coverage -> {cqr_cov_str}")
            print(f"Saved models & lockbox predictions -> {artifacts_dir}")

        resolved_cfg_path = artifacts_dir / "resolved_config.yaml"
        with resolved_cfg_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        mlflow.log_artifact(str(resolved_cfg_path))

    return preds_path


if __name__ == "__main__":
    train_model()