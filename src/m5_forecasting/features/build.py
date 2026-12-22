from collections.abc import Callable
from pathlib import Path

import polars as pl
import yaml


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def add_lag_features(
    lf: pl.LazyFrame, *, horizon: int, windows: list[int]
) -> pl.LazyFrame:
    for lag in windows:
        if lag < horizon:
            raise ValueError(
                f"Leakage risk: lag {lag} is smaller than forecast horizon {horizon}."
            )
    exprs = [
        pl.col("sales").shift(lag).over("id").cast(pl.Float32).alias(f"sales_lag_{lag}")
        for lag in windows
    ]
    return lf.with_columns(exprs)


def add_rolling_features(
    lf: pl.LazyFrame, *, horizon: int, windows: list[int], shift: int
) -> pl.LazyFrame:
    if shift < horizon:
        raise ValueError(
            f"Leakage risk: rolling shift {shift} is smaller than horizon {horizon}."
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
    lf: pl.LazyFrame, *, horizon: int, pct_change_windows: list[int]
) -> pl.LazyFrame:
    exprs = [
        pl.col("sell_price")
        .pct_change(n=w)
        .over("id")
        .cast(pl.Float32)
        .alias(f"price_pct_change_{w}")
        for w in pct_change_windows
    ]
    return lf.with_columns(exprs)


def add_calendar_features(lf: pl.LazyFrame, *, horizon: int) -> pl.LazyFrame:
    # In M5 calendar.csv, wday 1 = Saturday and wday 2 = Sunday
    return lf.with_columns(
        pl.col("date").dt.day().cast(pl.Int8).alias("day_of_month"),
        pl.col("wday").is_in([1, 2]).cast(pl.Int8).alias("is_weekend"),
        pl.col("event_name_1").is_not_null().cast(pl.Int8).alias("has_event"),
    )


FEATURE_REGISTRY: dict[str, Callable[..., pl.LazyFrame]] = {
    "lags": add_lag_features,
    "rolling": add_rolling_features,
    "price": add_price_features,
    "calendar": add_calendar_features,
}


def apply_feature_pipeline(lf: pl.LazyFrame, feat_cfg: dict) -> pl.LazyFrame:
    horizon: int = feat_cfg["horizon"]
    steps: dict = feat_cfg["steps"]

    for name, params in steps.items():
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

        fn = FEATURE_REGISTRY[name]
        lf = fn(lf, horizon=horizon, **params)

    return lf


def build_features(config_path: Path = Path("configs/base.yaml")) -> Path:
    cfg = load_config(config_path)
    processed_dir = Path(cfg["paths"]["processed_dir"])
    input_path = processed_dir / "sales_long.parquet"
    output_path = processed_dir / "features.parquet"

    lf = pl.scan_parquet(input_path)
    lf = apply_feature_pipeline(lf, cfg["features"])

    df = lf.collect()
    df.write_parquet(output_path)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Saved {df.height:,} rows x {df.width} cols -> {output_path} ({size_mb:.1f} MB)")
    return output_path


if __name__ == "__main__":
    build_features()