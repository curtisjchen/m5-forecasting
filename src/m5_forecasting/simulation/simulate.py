from pathlib import Path

import numpy as np
import polars as pl
import yaml

QUANTILE_GRID = [
    (0.50, "pred_p50"),
    (0.80, "pred_p80"),
    (0.90, "pred_p90"),
    (0.95, "pred_p95"),
]


def load_config(config_path: Path) -> dict:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_critical_ratio(underage_rate: float, overage_rate: float) -> float:
    """Compute Newsvendor critical ratio c_u / (c_u + c_o)."""
    if underage_rate <= 0 or overage_rate <= 0:
        raise ValueError("Both underage_rate and overage_rate must be positive.")
    return float(underage_rate / (underage_rate + overage_rate))


def select_review_cycles(df: pl.DataFrame, review_period_days: int = 7) -> pl.DataFrame:
    """Select non-overlapping periodic review dates spaced by review_period_days."""
    min_date = df["date"].min()
    return (
        df.with_columns(
            (pl.col("date") - pl.lit(min_date)).dt.total_days().alias("_day_offset")
        )
        .filter((pl.col("_day_offset") % review_period_days) == 0)
        .with_columns((pl.col("_day_offset") // review_period_days).alias("cycle"))
        .drop("_day_offset")
        .sort(["cycle", "id"])
    )


def attach_economics_and_newsvendor(df: pl.DataFrame, sim_cfg: dict) -> pl.DataFrame:
    """Attach category margin/holding rates and interpolated Newsvendor target."""
    cat_econ: dict = sim_cfg.get("category_economics", {})
    default_econ: dict = sim_cfg["default_economics"]

    margin_map = {k: float(v["gross_margin_rate"]) for k, v in cat_econ.items()}
    holding_map = {k: float(v["weekly_holding_rate"]) for k, v in cat_econ.items()}

    df = df.with_columns(
        pl.col("cat_id")
        .cast(pl.String)
        .replace_strict(margin_map, default=float(default_econ["gross_margin_rate"]))
        .cast(pl.Float32)
        .alias("gross_margin_rate"),
        pl.col("cat_id")
        .cast(pl.String)
        .replace_strict(holding_map, default=float(default_econ["weekly_holding_rate"]))
        .cast(pl.Float32)
        .alias("weekly_holding_rate"),
    ).with_columns(
        (
            pl.col("gross_margin_rate")
            / (pl.col("gross_margin_rate") + pl.col("weekly_holding_rate"))
        )
        .cast(pl.Float32)
        .alias("critical_ratio")
    )

    nv_target = interpolate_quantile_forecast(df, cr_col="critical_ratio")
    return df.with_columns(pl.Series("newsvendor", nv_target, dtype=pl.Float32))


def interpolate_quantile_forecast(df: pl.DataFrame, cr_col: str) -> np.ndarray:
    """Linearly interpolate target stock from the trained quantile grid for each row."""
    alphas = np.array([q for q, _ in QUANTILE_GRID], dtype=np.float64)
    q_matrix = np.column_stack([df[col].to_numpy() for _, col in QUANTILE_GRID])
    crs = np.clip(df[cr_col].to_numpy().astype(np.float64), alphas[0], alphas[-1])

    upper_idx = np.clip(np.searchsorted(alphas, crs, side="right"), 1, len(alphas) - 1)
    lower_idx = upper_idx - 1

    a_low = alphas[lower_idx]
    a_high = alphas[upper_idx]
    weight = (crs - a_low) / (a_high - a_low)

    rows = np.arange(len(crs))
    q_low = q_matrix[rows, lower_idx]
    q_high = q_matrix[rows, upper_idx]
    return q_low + weight * (q_high - q_low)


def simulate_periodic_review(
    cycles_df: pl.DataFrame, policy_col: str, policy_name: str
) -> pl.DataFrame:
    """Simulate weekly order-up-to (R, S) replenishment with inventory carryover."""
    cycle_ids = sorted(cycles_df["cycle"].unique().to_list())
    results: list[pl.DataFrame] = []
    carryover_df: pl.DataFrame | None = None

    for cycle in cycle_ids:
        week_df = cycles_df.filter(pl.col("cycle") == cycle)

        if carryover_df is None:
            # Start Cycle 0 freshly stocked to the policy's order-up-to level
            week_df = week_df.with_columns(
                pl.col(policy_col).ceil().cast(pl.Float32).alias("start_inv"),
                pl.col(policy_col).ceil().cast(pl.Float32).alias("target_stock"),
            ).with_columns(
                pl.col("target_stock").alias("order_qty"),
                pl.col("target_stock").alias("available_stock"),
            )
        else:
            week_df = (
                week_df.join(carryover_df, on="id", how="left")
                .with_columns(
                    pl.col("start_inv").fill_null(0.0).cast(pl.Float32),
                    pl.col(policy_col).ceil().cast(pl.Float32).alias("target_stock"),
                )
                .with_columns(
                    pl.max_horizontal(
                        pl.lit(0.0), pl.col("target_stock") - pl.col("start_inv")
                    ).alias("order_qty"),
                    pl.max_horizontal(
                        pl.col("start_inv"), pl.col("target_stock")
                    ).alias("available_stock"),
                )
            )

        week_df = week_df.with_columns(
            pl.min_horizontal("available_stock", "target_sales").alias("units_sold"),
            pl.max_horizontal(
                pl.lit(0.0), pl.col("target_sales") - pl.col("available_stock")
            ).alias("lost_sales"),
            pl.max_horizontal(
                pl.lit(0.0), pl.col("available_stock") - pl.col("target_sales")
            ).alias("ending_inv"),
        ).with_columns(
            (pl.col("units_sold") * pl.col("sell_price")).alias("revenue"),
            (
                pl.col("ending_inv")
                * pl.col("sell_price")
                * pl.col("weekly_holding_rate")
            ).alias("holding_cost"),
            (
                pl.col("lost_sales")
                * pl.col("sell_price")
                * pl.col("gross_margin_rate")
            ).alias("stockout_cost"),
            (pl.col("lost_sales") == 0.0).cast(pl.Float32).alias("no_stockout"),
            pl.lit(policy_name).alias("policy"),
        ).with_columns(
            (pl.col("holding_cost") + pl.col("stockout_cost")).alias("total_cost"),
            (
                pl.col("revenue") * pl.col("gross_margin_rate")
                - pl.col("holding_cost")
            ).alias("net_profit"),
        )

        carryover_df = week_df.select(
            pl.col("id"), pl.col("ending_inv").alias("start_inv")
        )
        results.append(week_df)

    return pl.concat(results, how="vertical")


def aggregate_hierarchy(sim_df: pl.DataFrame) -> pl.DataFrame:
    """Roll up SKU-cycle simulation outcomes to store, category, and department levels."""
    sim_df = sim_df.with_columns(
        pl.col("store_id").cast(pl.String),
        pl.col("cat_id").cast(pl.String),
        pl.col("dept_id").cast(pl.String),
    )

    levels = [
        ("store", ["policy", "store_id"]),
        ("category", ["policy", "store_id", "cat_id"]),
        ("department", ["policy", "store_id", "cat_id", "dept_id"]),
    ]

    frames: list[pl.DataFrame] = []
    for level_name, group_cols in levels:
        agg = (
            sim_df.group_by(group_cols)
            .agg(
                pl.col("target_sales").sum().alias("total_demand"),
                pl.col("units_sold").sum().alias("units_sold"),
                pl.col("lost_sales").sum().alias("lost_sales"),
                pl.col("ending_inv").mean().alias("avg_ending_inv"),
                pl.col("no_stockout").mean().alias("cycle_service_level"),
                pl.col("revenue").sum().alias("revenue"),
                pl.col("holding_cost").sum().alias("holding_cost"),
                pl.col("stockout_cost").sum().alias("stockout_cost"),
                pl.col("total_cost").sum().alias("total_cost"),
                pl.col("net_profit").sum().alias("net_profit"),
            )
            .with_columns(
                pl.lit(level_name).alias("level"),
                (pl.col("units_sold") / pl.col("total_demand")).alias("fill_rate"),
            )
        )
        for missing_col in ("cat_id", "dept_id"):
            if missing_col not in agg.columns:
                agg = agg.with_columns(pl.lit("ALL").alias(missing_col))

        frames.append(
            agg.select(
                [
                    "level",
                    "policy",
                    "store_id",
                    "cat_id",
                    "dept_id",
                    "total_demand",
                    "units_sold",
                    "lost_sales",
                    "fill_rate",
                    "cycle_service_level",
                    "avg_ending_inv",
                    "revenue",
                    "holding_cost",
                    "stockout_cost",
                    "total_cost",
                    "net_profit",
                ]
            )
        )

    return pl.concat(frames, how="vertical").sort(
        ["level", "store_id", "cat_id", "dept_id", "total_cost"]
    )


def run_simulation(config_path: Path = Path("configs/base.yaml")) -> Path:
    """Run all configured stocking policies on lockbox predictions and save rollups."""
    cfg = load_config(config_path)
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    sim_cfg = cfg["simulation"]

    preds_path = artifacts_dir / "lockbox_predictions.parquet"
    preds_df = pl.read_parquet(preds_path)

    cycles_df = select_review_cycles(
        preds_df, review_period_days=sim_cfg["review_period_days"]
    )
    cycles_df = attach_economics_and_newsvendor(cycles_df, sim_cfg)

    n_cycles = cycles_df["cycle"].n_unique()
    n_skus = cycles_df["id"].n_unique()
    print(f"Simulating {n_cycles} non-overlapping weekly cycles across {n_skus:,} SKUs...")

    policy_frames = [
        simulate_periodic_review(cycles_df, policy_col=p, policy_name=p)
        for p in sim_cfg["policies"]
    ]
    sku_sim_df = pl.concat(policy_frames, how="vertical")
    hierarchy_df = aggregate_hierarchy(sku_sim_df)

    sku_out = artifacts_dir / "sim_sku_cycles.parquet"
    hier_out = artifacts_dir / "sim_hierarchy.parquet"
    sku_sim_df.write_parquet(sku_out)
    hierarchy_df.write_parquet(hier_out)

    store_summary = hierarchy_df.filter(pl.col("level") == "store").sort("total_cost")
    print("\nStore-Level Policy Comparison (Sorted by Lowest Total Cost):")
    print(
        f"{'Policy':<12} | {'Fill Rate':>9} | {'CSL':>7} | "
        f"{'Holding $':>10} | {'Stockout $':>10} | {'Total Cost $':>12} | {'Net Profit $':>12}"
    )
    print("-" * 88)
    for row in store_summary.iter_rows(named=True):
        print(
            f"{row['policy']:<12} | {row['fill_rate']:>8.2%} | "
            f"{row['cycle_service_level']:>6.1%} | "
            f"{row['holding_cost']:>10,.2f} | {row['stockout_cost']:>10,.2f} | "
            f"{row['total_cost']:>12,.2f} | {row['net_profit']:>12,.2f}"
        )

    print(f"\nSaved simulation artifacts -> {hier_out} & {sku_out}")
    return hier_out


if __name__ == "__main__":
    run_simulation()