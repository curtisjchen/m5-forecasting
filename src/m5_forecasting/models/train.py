from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import polars as pl
import yaml


@dataclass(frozen=True)
class FoldSplit:
    fold: int
    train_start: date | None
    train_end: date
    val_start: date
    val_end: date


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_rolling_splits(
    max_date: date,
    *,
    test_days: int,
    n_folds: int,
    val_days: int,
    step_days: int,
    train_days: int | None = None,
) -> tuple[list[FoldSplit], date, date]:
    if step_days < val_days:
        raise ValueError(
            f"step_days ({step_days}) must be >= val_days ({val_days}) "
            "to prevent overlapping validation folds."
        )

    lockbox_end = max_date
    lockbox_start = max_date - timedelta(days=test_days - 1)
    latest_val_end = lockbox_start - timedelta(days=1)

    folds: list[FoldSplit] = []
    for i in range(n_folds):
        val_end = latest_val_end - timedelta(days=i * step_days)
        val_start = val_end - timedelta(days=val_days - 1)
        train_end = val_start - timedelta(days=1)
        train_start = (
            val_start - timedelta(days=train_days) if train_days is not None else None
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
    cond = pl.col("date") <= end
    if start is not None:
        cond = cond & (pl.col("date") >= start)
    return df.filter(cond)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_pred - y_true
    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))
    total_actual = float(np.sum(y_true))
    wape = float(np.sum(np.abs(errors)) / total_actual) if total_actual > 0 else 0.0
    bias = float(np.sum(errors) / total_actual) if total_actual > 0 else 0.0
    return {"rmse": rmse, "mae": mae, "wape": wape, "bias": bias}


def train_model(config_path: Path = Path("configs/base.yaml")) -> Path | None:
    cfg = load_config(config_path)
    processed_dir = Path(cfg["paths"]["processed_dir"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = cfg["training"]
    cv_cfg = train_cfg["cv"]
    feature_cols: list[str] = train_cfg["feature_cols"]
    cat_cols: list[str] = train_cfg["categorical_cols"]
    train_days: int | None = train_cfg.get("train_days")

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
        train_days=train_days,
    )

    preds_path: Path | None = None
    mlflow.set_experiment(train_cfg["experiment_name"])

    with mlflow.start_run():
        mlflow.log_params(train_cfg["lgbm_params"])
        mlflow.log_params(
            {
                "test_days": train_cfg["test_days"],
                "evaluate_lockbox": train_cfg["evaluate_lockbox"],
                "train_days": str(train_days),
                "n_folds": cv_cfg["n_folds"],
                "val_days": cv_cfg["val_days"],
                "step_days": cv_cfg["step_days"],
                "n_features": len(feature_cols),
            }
        )

        # 2. Run 4-fold Rolling-Origin Time-Series CV strictly before lockbox_start
        fold_metrics_list: list[dict[str, float]] = []
        best_iterations: list[int] = []

        for split in folds:
            train_df = filter_date_window(df, split.train_start, split.train_end)
            val_df = filter_date_window(df, split.val_start, split.val_end)

            X_train = train_df.select(feature_cols).to_pandas()
            y_train = train_df["sales"].to_numpy()
            X_val = val_df.select(feature_cols).to_pandas()
            y_val = val_df["sales"].to_numpy()

            model = lgb.LGBMRegressor(**train_cfg["lgbm_params"])
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )

            y_pred = np.clip(model.predict(X_val), 0.0, None)
            metrics = compute_metrics(y_val, y_pred)
            fold_metrics_list.append(metrics)
            best_iterations.append(int(model.best_iteration_))

            for name, val in metrics.items():
                mlflow.log_metric(f"fold_{split.fold}_{name}", val)
            mlflow.log_metric(f"fold_{split.fold}_best_iter", float(model.best_iteration_))

            print(
                f"Fold {split.fold} ({split.val_start} to {split.val_end}) -> "
                f"RMSE: {metrics['rmse']:.4f} | WAPE: {metrics['wape']:.2%} | "
                f"Bias: {metrics['bias']:+.2%} | iters: {model.best_iteration_}"
            )

        # 3. Log mean and std across folds to check both accuracy and stability
        summary: dict[str, float] = {}
        for name in ("rmse", "mae", "wape", "bias"):
            vals = [m[name] for m in fold_metrics_list]
            summary[f"cv_mean_{name}"] = float(np.mean(vals))
            summary[f"cv_std_{name}"] = float(np.std(vals))

        mean_best_iter = max(1, int(round(float(np.mean(best_iterations)))))
        summary["cv_mean_best_iter"] = float(mean_best_iter)
        mlflow.log_metrics(summary)

        print(
            f"\nCV Summary ({len(folds)} folds) -> "
            f"WAPE: {summary['cv_mean_wape']:.2%} +/- {summary['cv_std_wape']:.2%} | "
            f"RMSE: {summary['cv_mean_rmse']:.4f} +/- {summary['cv_std_rmse']:.4f} | "
            f"Avg iters: {mean_best_iter}"
        )

        # 4. Optional Lockbox Evaluation (refit with fixed n_estimators, zero lockbox leakage)
        if train_cfg.get("evaluate_lockbox", False):
            refit_end = lockbox_start - timedelta(days=1)
            refit_start = (
                lockbox_start - timedelta(days=train_days) if train_days is not None else None
            )
            refit_df = filter_date_window(df, refit_start, refit_end)
            lockbox_df = filter_date_window(df, lockbox_start, lockbox_end)

            X_refit = refit_df.select(feature_cols).to_pandas()
            y_refit = refit_df["sales"].to_numpy()
            X_lockbox = lockbox_df.select(feature_cols).to_pandas()
            y_lockbox = lockbox_df["sales"].to_numpy()

            refit_params = {**train_cfg["lgbm_params"], "n_estimators": mean_best_iter}
            final_model = lgb.LGBMRegressor(**refit_params)
            final_model.fit(X_refit, y_refit)

            y_lockbox_pred = np.clip(final_model.predict(X_lockbox), 0.0, None)
            lockbox_metrics = compute_metrics(y_lockbox, y_lockbox_pred)
            mlflow.log_metrics({f"lockbox_{k}": v for k, v in lockbox_metrics.items()})

            model_path = artifacts_dir / "model.txt"
            final_model.booster_.save_model(str(model_path))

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
            ]
            lockbox_preds = lockbox_df.select(pred_cols).with_columns(
                pl.Series("pred_sales", y_lockbox_pred, dtype=pl.Float32)
            )
            preds_path = artifacts_dir / "lockbox_predictions.parquet"
            lockbox_preds.write_parquet(preds_path)

            print(
                f"Lockbox ({lockbox_start} to {lockbox_end}) -> "
                f"RMSE: {lockbox_metrics['rmse']:.4f} | "
                f"WAPE: {lockbox_metrics['wape']:.2%} | "
                f"Bias: {lockbox_metrics['bias']:+.2%}"
            )
            print(f"Saved final model & lockbox predictions -> {artifacts_dir}")

        resolved_cfg_path = artifacts_dir / "resolved_config.yaml"
        with resolved_cfg_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        mlflow.log_artifact(str(resolved_cfg_path))

    return preds_path


if __name__ == "__main__":
    train_model()