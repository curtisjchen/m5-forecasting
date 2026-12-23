from collections.abc import Callable
from pathlib import Path

import polars as pl

from m5_forecasting.config import load_config, parse_config_arg


def add_lead_time_target(lf: pl.LazyFrame, *, lead_time_days: int) -> pl.LazyFrame:
    """Compute cumulative sales over [t, t + lead_time_days - 1] per series."""
    if lead_time_days < 1:
        raise ValueError(f"lead_time_days must be >= 1, got {lead_time_days}.")
    return lf.with_columns(
        pl.col("sales")
        .cast(pl.Float32)
        .rolling_sum(window_size=lead_time_days)
        .shift(-(lead_time_days - 1))
        .over("id")
        .alias("target_sales")
    )


def add_lag_features(
    lf: pl.LazyFrame, *, lead_time_days: int, windows: list[int]
) -> pl.LazyFrame:
    """Add past daily sales lags strictly prior to forecast origin day t."""
    for lag in windows:
        if lag < 1:
            raise ValueError(
                f"Leakage risk: lag {lag} must be >= 1 because day t is in the target."
            )
    exprs = [
        pl.col("sales").shift(lag).over("id").cast(pl.Float32).alias(f"sales_lag_{lag}")
        for lag in windows
    ]
    return lf.with_columns(exprs)


def add_rolling_features(
    lf: pl.LazyFrame, *, lead_time_days: int, windows: list[int], shift: int
) -> pl.LazyFrame:
    """Add shifted rolling mean and std of past daily sales per series."""
    if shift < 1:
        raise ValueError(
            f"Leakage risk: rolling shift {shift} must be >= 1 to exclude day t."
        )
    exprs = []
    for w in windows:
        shifted = pl.col("sales").shift(shift)
        exprs.append(
            shifted.rolling_mean(window_size=w)
            .over("id")
            .cast(pl.Float32)
            .alias(f"sales_rmean_{w}_s{shift}")
        )
        exprs.append(
            shifted.rolling_std(window_size=w)
            .over("id")
            .cast(pl.Float32)
            .alias(f"sales_rstd_{w}_s{shift}")
        )
    return lf.with_columns(exprs)


def add_price_features(
    lf: pl.LazyFrame, *, lead_time_days: int, pct_change_windows: list[int]
) -> pl.LazyFrame:
    """Add backward price percentage changes known at forecast origin t."""
    exprs = [
        pl.col("sell_price")
        .pct_change(n=w)
        .over("id")
        .cast(pl.Float32)
        .alias(f"price_pct_change_{w}")
        for w in pct_change_windows
    ]
    return lf.with_columns(exprs)


def add_calendar_features(lf: pl.LazyFrame, *, lead_time_days: int) -> pl.LazyFrame:
    """Add origin-day calendar indicators."""
    # In M5 calendar.csv, wday 1 = Saturday and wday 2 = Sunday
    return lf.with_columns(
        pl.col("date").dt.day().cast(pl.Int8).alias("day_of_month"),
        pl.col("wday").is_in([1, 2]).cast(pl.Int8).alias("is_weekend"),
        pl.col("event_name_1").is_not_null().cast(pl.Int8).alias("has_event"),
    )


def add_lead_time_covariates(
    lf: pl.LazyFrame, *, lead_time_days: int
) -> pl.LazyFrame:
    """Aggregate known-future prices, weekends, and events over [t, t + L - 1]."""
    fwd_shift = -(lead_time_days - 1)
    return lf.with_columns(
        pl.col("sell_price")
        .rolling_mean(window_size=lead_time_days)
        .shift(fwd_shift)
        .over("id")
        .cast(pl.Float32)
        .alias("lt_avg_price"),
        pl.col("sell_price")
        .rolling_min(window_size=lead_time_days)
        .shift(fwd_shift)
        .over("id")
        .cast(pl.Float32)
        .alias("lt_min_price"),
        pl.col("wday")
        .is_in([1, 2])
        .cast(pl.Int8)
        .rolling_sum(window_size=lead_time_days)
        .shift(fwd_shift)
        .over("id")
        .cast(pl.Int8)
        .alias("lt_weekend_days"),
        pl.col("event_name_1")
        .is_not_null()
        .cast(pl.Int8)
        .rolling_sum(window_size=lead_time_days)
        .shift(fwd_shift)
        .over("id")
        .cast(pl.Int8)
        .alias("lt_event_days"),
    )

def add_snap_features(lf: pl.LazyFrame, *, lead_time_days: int) -> pl.LazyFrame:
    """Add state-matched origin-day and 7-day lead-time SNAP indicators (CA, TX, WI)."""
    fwd_shift = -(lead_time_days - 1)
    snap_expr = (
        pl.when(pl.col("state_id") == "CA")
        .then(pl.col("snap_CA"))
        .when(pl.col("state_id") == "TX")
        .then(pl.col("snap_TX"))
        .when(pl.col("state_id") == "WI")
        .then(pl.col("snap_WI"))
        .otherwise(0)
        .cast(pl.Int8)
    )
    return lf.with_columns(
        snap_expr.alias("is_snap_day"),
        snap_expr.rolling_sum(window_size=lead_time_days)
        .shift(fwd_shift)
        .over("id")
        .cast(pl.Int8)
        .alias("lt_snap_days"),
    )


def add_cross_store_features(
    lf: pl.LazyFrame,
    *,
    lead_time_days: int = 7,
    by_state: bool = False,
) -> pl.LazyFrame:
    """Add leak-free leave-one-out peer-store demand and relative price features."""
    group_cols = ["item_id", "state_id", "date"] if by_state else ["item_id", "date"]
    n_7 = pl.col("sales_rmean_7_s1").count().over(group_cols)
    n_28 = pl.col("sales_rmean_28_s1").count().over(group_cols)

    return lf.with_columns(
        pl.when(n_7 > 1)
        .then(
            (
                pl.col("sales_rmean_7_s1").sum().over(group_cols)
                - pl.col("sales_rmean_7_s1")
            )
            / (n_7 - 1)
        )
        .otherwise(None)
        .cast(pl.Float32)
        .alias("item_peer_rmean_7_s1"),
        pl.when(n_28 > 1)
        .then(
            (
                pl.col("sales_rmean_28_s1").sum().over(group_cols)
                - pl.col("sales_rmean_28_s1")
            )
            / (n_28 - 1)
        )
        .otherwise(None)
        .cast(pl.Float32)
        .alias("item_peer_rmean_28_s1"),
        (pl.col("sell_price") / pl.col("sell_price").mean().over(group_cols))
        .cast(pl.Float32)
        .alias("price_rel_state"),
    )


FEATURE_REGISTRY: dict[str, Callable[..., pl.LazyFrame]] = {
    "lags": add_lag_features,
    "rolling": add_rolling_features,
    "price": add_price_features,
    "calendar": add_calendar_features,
    "lead_time_covariates": add_lead_time_covariates,
    "snap": add_snap_features,
    "cross_store": add_cross_store_features,
}


def apply_feature_pipeline(lf: pl.LazyFrame, feat_cfg: dict) -> pl.LazyFrame:
    """Apply lead-time target and all enabled feature registry steps."""
    lead_time_days: int = feat_cfg["lead_time_days"]
    lf = add_lead_time_target(lf, lead_time_days=lead_time_days)

    for name, params in feat_cfg["steps"].items():
        if params is None:
            continue
        if not isinstance(params, dict):
            raise ValueError(
                f"Expected dict or None for feature '{name}', got {type(params).__name__}"
            )
        if name not in FEATURE_REGISTRY:
            raise KeyError(
                f"Unknown feature '{name}'. Available: {list(FEATURE_REGISTRY)}"
            )
        lf = FEATURE_REGISTRY[name](lf, lead_time_days=lead_time_days, **params)

    return lf


def build_features(config_path: Path = Path("configs/base.yaml")) -> Path:
    """Build features.parquet from sales_long.parquet, dropping incomplete tail targets."""
    cfg = load_config(config_path)
    processed_dir = Path(cfg["paths"]["processed_dir"])
    input_path = processed_dir / "sales_long.parquet"
    output_path = processed_dir / "features.parquet"

    lf = pl.scan_parquet(input_path)
    lf = apply_feature_pipeline(lf, cfg["features"])

    df = lf.drop_nulls(subset=["target_sales"]).collect()
    df.write_parquet(output_path)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"Saved {df.height:,} rows x {df.width} cols -> {output_path} ({size_mb:.1f} MB) | "
        f"Date range: {df['date'].min()} to {df['date'].max()}"
    )
    return output_path


if __name__ == "__main__":
    build_features(parse_config_arg())