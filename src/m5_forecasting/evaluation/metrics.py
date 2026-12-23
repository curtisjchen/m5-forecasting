import json
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from m5_forecasting.config import load_config, parse_config_arg
from m5_forecasting.simulation.simulate import select_review_cycles

RAW_QUANTILE_GRID: list[tuple[float, str]] = [
    (0.50, "pred_p50"),
    (0.80, "pred_p80"),
    (0.90, "pred_p90"),
    (0.95, "pred_p95"),
]

CQR_QUANTILE_GRID: list[tuple[float, str]] = [
    (0.50, "cqr_p50"),
    (0.80, "cqr_p80"),
    (0.90, "cqr_p90"),
    (0.95, "cqr_p95"),
]


def compute_sku_scales_and_weights(
    history_df: pl.DataFrame,
    *,
    lead_time_days: int = 7,
    weight_window_days: int = 28,
) -> pl.DataFrame:
    """Compute leak-free per-SKU naive 7-day scales and trailing dollar weights.

    Scales are computed from each SKU's first active sale onward using the
    non-overlapping `lead_time_days`-step naive residual of `target_sales`.
    Dollar weights use trailing `weight_window_days` revenue (`sales * sell_price`).
    """
    ordered = history_df.sort(["id", "date"])
    max_hist_date: date = ordered["date"].max()
    weight_start = max_hist_date - timedelta(days=weight_window_days - 1)

    # 1. Trailing 28-day dollar revenue per SKU
    weights_df = (
        ordered.filter(pl.col("date") >= weight_start)
        .group_by("id")
        .agg(
            (pl.col("sales").cast(pl.Float64) * pl.col("sell_price").cast(pl.Float64))
            .sum()
            .fill_null(0.0)
            .alias("dollar_sales_28d")
        )
    )

    # 2. Active-history naive 7-day step residuals: Y_t - Y_{t - L}
    active = (
        ordered.with_columns(
            pl.col("sales").cum_sum().over("id").alias("_cum_sales"),
            (
                pl.col("target_sales").cast(pl.Float64)
                - pl.col("target_sales").cast(pl.Float64).shift(lead_time_days).over("id")
            ).alias("_naive_diff"),
        )
        .filter(pl.col("_cum_sales") > 0)
        .drop_nulls(subset=["_naive_diff"])
    )

    scales_df = active.group_by("id").agg(
        (pl.col("_naive_diff") ** 2).mean().alias("rmsse_denom"),
        pl.col("_naive_diff").abs().mean().alias("spl_denom"),
    )

    return scales_df.join(weights_df, on="id", how="left").with_columns(
        pl.col("dollar_sales_28d").fill_null(0.0)
    )


def compute_wrmsse(
    eval_df: pl.DataFrame,
    scales_df: pl.DataFrame,
    *,
    pred_col: str,
    target_col: str = "target_sales",
) -> dict[str, float]:
    """Compute Dollar-Weighted RMSSE, WAPE, and Bias for a point forecast column."""
    sku_err = (
        eval_df.group_by("id")
        .agg(
            ((pl.col(target_col) - pl.col(pred_col)).cast(pl.Float64) ** 2)
            .mean()
            .alias("mse")
        )
        .join(scales_df, on="id", how="inner")
        .filter((pl.col("rmsse_denom") > 0.0) & pl.col("rmsse_denom").is_finite())
    )

    total_dollars = float(sku_err["dollar_sales_28d"].sum())
    if sku_err.height == 0 or total_dollars <= 0.0:
        raise ValueError(f"Cannot compute WRMSSE for {pred_col!r}: no valid weighted SKUs.")

    scored = sku_err.with_columns(
        (pl.col("mse") / pl.col("rmsse_denom")).sqrt().alias("rmsse"),
        (pl.col("dollar_sales_28d") / total_dollars).alias("weight"),
    )
    wrmsse = float((scored["weight"] * scored["rmsse"]).sum())

    total_actual = float(eval_df[target_col].sum())
    abs_err = float((eval_df[pred_col] - eval_df[target_col]).abs().sum())
    signed_err = float((eval_df[pred_col] - eval_df[target_col]).sum())

    return {
        "wrmsse": wrmsse,
        "wape": abs_err / total_actual if total_actual > 0 else 0.0,
        "bias": signed_err / total_actual if total_actual > 0 else 0.0,
        "n_skus_scored": float(scored.height),
    }


def compute_wspl(
    eval_df: pl.DataFrame,
    scales_df: pl.DataFrame,
    *,
    quantile_grid: list[tuple[float, str]],
    target_col: str = "target_sales",
) -> dict[str, float]:
    """Compute Dollar-Weighted Scaled Pinball Loss (WSPL) across a quantile grid."""
    pinball_exprs = []
    pinball_cols = []
    for alpha, col_name in quantile_grid:
        err = pl.col(target_col).cast(pl.Float64) - pl.col(col_name).cast(pl.Float64)
        pb_col = f"_pb_{col_name}"
        pinball_cols.append(pb_col)
        pinball_exprs.append(
            pl.when(err >= 0.0)
            .then(alpha * err)
            .otherwise((alpha - 1.0) * err)
            .mean()
            .alias(pb_col)
        )

    sku_pb = (
        eval_df.group_by("id")
        .agg(pinball_exprs)
        .join(scales_df, on="id", how="inner")
        .filter((pl.col("spl_denom") > 0.0) & pl.col("spl_denom").is_finite())
    )

    total_dollars = float(sku_pb["dollar_sales_28d"].sum())
    if sku_pb.height == 0 or total_dollars <= 0.0:
        raise ValueError("Cannot compute WSPL: no valid weighted SKUs.")

    mean_pb_expr = sum(pl.col(c) for c in pinball_cols) / len(pinball_cols)
    scored = sku_pb.with_columns(
        mean_pb_expr.alias("sku_mean_pinball"),
        (mean_pb_expr / pl.col("spl_denom")).alias("spl"),
        (pl.col("dollar_sales_28d") / total_dollars).alias("weight"),
    )

    return {
        "wspl": float((scored["weight"] * scored["spl"]).sum()),
        "mean_pinball": float(scored["sku_mean_pinball"].mean()),
        "n_skus_scored": float(scored.height),
    }


def evaluate_lockbox(config_path: Path = Path("configs/base.yaml")) -> dict:
    """Run Dollar-Weighted RMSSE and WSPL evaluation on non-overlapping lockbox cycles."""
    cfg = load_config(config_path)
    processed_dir = Path(cfg["paths"]["processed_dir"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    lead_time_days: int = cfg["training"]["lead_time_days"]

    preds_df = pl.read_parquet(artifacts_dir / "lockbox_predictions.parquet")
    lockbox_start: date = preds_df["date"].min()
    refit_end = lockbox_start - timedelta(days=lead_time_days)

    # Load only needed columns lazily from features.parquet
    feat_lf = pl.scan_parquet(processed_dir / "features.parquet")
    history_df = (
        feat_lf.filter(pl.col("date") <= refit_end)
        .select(["id", "date", "sales", "sell_price", "target_sales"])
        .collect()
    )
    scales_df = compute_sku_scales_and_weights(
        history_df, lead_time_days=lead_time_days
    )

    # Attach non-ML 7-day point baselines to lockbox cycles
    baseline_feats = (
        feat_lf.filter(pl.col("date") >= lockbox_start)
        .select(
            [
                "id",
                "date",
                (pl.col("sales_rmean_7_s1") * lead_time_days)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("baseline_snaive"),
                (pl.col("sales_rmean_28_s1") * lead_time_days)
                .fill_null(0.0)
                .cast(pl.Float32)
                .alias("baseline_erp_28d"),
            ]
        )
        .collect()
    )
    cycles_df = select_review_cycles(
        preds_df, review_period_days=cfg["simulation"]["review_period_days"]
    ).join(baseline_feats, on=["id", "date"], how="left")

    point_models = {
        "LightGBM Tweedie": "pred_mean",
        "28-Day Avg (ERP)": "baseline_erp_28d",
        "Seasonal Naive": "baseline_snaive",
    }
    point_results = {
        label: compute_wrmsse(cycles_df, scales_df, pred_col=col)
        for label, col in point_models.items()
    }

    prob_results: dict[str, dict[str, float]] = {
        "LightGBM Raw Quantiles": compute_wspl(
            cycles_df, scales_df, quantile_grid=RAW_QUANTILE_GRID
        )
    }
    cqr_cols = {col for _, col in CQR_QUANTILE_GRID}
    if cqr_cols.issubset(cycles_df.columns):
        prob_results["LightGBM CQR Quantiles"] = compute_wspl(
            cycles_df, scales_df, quantile_grid=CQR_QUANTILE_GRID
        )

    # Per-store WRMSSE breakdown when evaluating multiple stores
    per_store: dict[str, dict[str, float]] = {}
    stores = sorted(cycles_df["store_id"].cast(pl.String).unique().to_list())
    if len(stores) > 1:
        for store in stores:
            s_df = cycles_df.filter(pl.col("store_id").cast(pl.String) == store)
            per_store[store] = {
                label: compute_wrmsse(s_df, scales_df, pred_col=col)["wrmsse"]
                for label, col in point_models.items()
            }

    report = {
        "config": str(config_path),
        "lockbox_cycles": int(cycles_df["date"].n_unique()),
        "total_skus": int(cycles_df["id"].n_unique()),
        "point_metrics": point_results,
        "probabilistic_metrics": prob_results,
        "per_store_wrmsse": per_store,
    }

    out_path = artifacts_dir / "eval_metrics.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\nM5 Scale-Free Lockbox Evaluation "
        f"({report['lockbox_cycles']} weekly cycles | {report['total_skus']:,} SKUs):"
    )
    print("\nPoint Accuracy (Lower is Better):")
    print(f"{'Model':<22} | {'WRMSSE':>8} | {'WAPE':>8} | {'Bias':>8} | {'SKUs':>7}")
    print("-" * 64)
    for label, m in point_results.items():
        print(
            f"{label:<22} | {m['wrmsse']:>8.4f} | {m['wape']:>7.2%} | "
            f"{m['bias']:>+7.2%} | {int(m['n_skus_scored']):>7,}"
        )

    print("\nProbabilistic Accuracy (Lower is Better):")
    print(f"{'Quantile Grid':<24} | {'WSPL':>8} | {'Pinball':>8} | {'SKUs':>7}")
    print("-" * 56)
    for label, m in prob_results.items():
        print(
            f"{label:<24} | {m['wspl']:>8.4f} | {m['mean_pinball']:>8.4f} | "
            f"{int(m['n_skus_scored']):>7,}"
        )

    if per_store:
        print("\nPer-Store WRMSSE:")
        header = f"{'Store':<8} | " + " | ".join(f"{k:>18}" for k in point_models)
        print(header)
        print("-" * len(header))
        for store, vals in per_store.items():
            row = f"{store:<8} | " + " | ".join(
                f"{vals[k]:>18.4f}" for k in point_models
            )
            print(row)

    print(f"\nSaved evaluation report -> {out_path}")
    return report


if __name__ == "__main__":
    evaluate_lockbox(parse_config_arg())