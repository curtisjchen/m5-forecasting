from pathlib import Path

import polars as pl
import yaml
from m5_forecasting.config import load_config, parse_config_arg


def build_long_sales(config_path: Path = Path("configs/base.yaml")) -> Path:
    cfg = load_config(config_path)
    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    stores: list[str] | None = cfg["data"].get("stores")

    # 1. Load raw sales (optionally filtered to selected stores)
    sales = pl.read_csv(raw_dir / cfg["data"]["sales_file"])
    if stores:
        sales = sales.filter(pl.col("store_id").is_in(stores))

    # 2. Unpivot wide day columns (d_1..d_1941) into long format
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    sales_long = sales.unpivot(
        index=id_cols, 
        variable_name="d",
        value_name="sales",
    ).with_columns(pl.col("sales").cast(pl.Int16))

    # 3. Join calendar metadata
    calendar = pl.read_csv(raw_dir / "calendar.csv").with_columns(
        pl.col("date").str.to_date("%Y-%m-%d"),
        pl.col("wm_yr_wk").cast(pl.Int32),
        pl.col("wday").cast(pl.Int8),
        pl.col("month").cast(pl.Int8),
        pl.col("year").cast(pl.Int16),
        pl.col("snap_CA").cast(pl.Int8),
        pl.col("snap_TX").cast(pl.Int8),
        pl.col("snap_WI").cast(pl.Int8),
    )

    # 4. Join sell prices (inner join drops pre-release rows with no price)
    prices = pl.read_csv(raw_dir / "sell_prices.csv").with_columns(
        pl.col("wm_yr_wk").cast(pl.Int32),
        pl.col("sell_price").cast(pl.Float32),
    )

    df = (
        sales_long.join(calendar, on="d", how="left")
        .join(prices, on=["store_id", "item_id", "wm_yr_wk"], how="inner")
        .sort(["id", "date"])
    )

    output_path = processed_dir / "sales_long.parquet"
    df.write_parquet(output_path)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Saved {df.height:,} rows x {df.width} cols -> {output_path} ({size_mb:.1f} MB)")
    return output_path


if __name__ == "__main__":
    build_long_sales(parse_config_arg())