from datetime import date

import numpy as np
import polars as pl
import pytest

from m5_forecasting.simulation.simulate import (
    aggregate_hierarchy,
    attach_economics_and_newsvendor,
    compute_critical_ratio,
    interpolate_quantile_forecast,
    simulate_periodic_review,
)


def test_critical_ratio_and_quantile_interpolation() -> None:
    # margin = 0.25, holding = 0.05 -> CR = 0.8333...
    cr = compute_critical_ratio(0.25, 0.05)
    assert np.isclose(cr, 0.25 / 0.30)

    df = pl.DataFrame(
        {
            "critical_ratio": [0.85, 0.99],
            "pred_p50": [5.0, 5.0],
            "pred_p80": [10.0, 10.0],
            "pred_p90": [20.0, 20.0],
            "pred_p95": [25.0, 25.0],
        }
    )
    interp = interpolate_quantile_forecast(df, cr_col="critical_ratio")
    # 0.85 is halfway between 0.80 (10.0) and 0.90 (20.0) -> 15.0; 0.99 clamps to P95 (25.0)
    assert np.isclose(interp[0], 15.0)
    assert np.isclose(interp[1], 25.0)


def test_periodic_review_carryover_and_hierarchy_conservation() -> None:
    cycles_df = pl.DataFrame(
        {
            "id": ["ITEM_1_CA_1", "ITEM_1_CA_1"],
            "item_id": ["ITEM_1", "ITEM_1"],
            "dept_id": ["FOODS_1", "FOODS_1"],
            "cat_id": ["FOODS", "FOODS"],
            "store_id": ["CA_1", "CA_1"],
            "date": [date(2016, 4, 19), date(2016, 4, 26)],
            "cycle": [0, 1],
            "sell_price": [10.0, 10.0],
            "target_sales": [6.0, 12.0],
            "pred_p90": [10.0, 10.0],
            "gross_margin_rate": [0.30, 0.30],
            "weekly_holding_rate": [0.05, 0.05],
        }
    )

    sim_df = simulate_periodic_review(cycles_df, policy_col="pred_p90", policy_name="pred_p90")

    # Cycle 0: stock 10, demand 6 -> sold 6, lost 0, ending_inv 4
    assert sim_df["ending_inv"][0] == pytest.approx(4.0)
    assert sim_df["holding_cost"][0] == pytest.approx(4.0 * 10.0 * 0.05)

    # Cycle 1: carryover 4, target 10 -> order only 6, demand 12 -> sold 10, lost 2
    assert sim_df["start_inv"][1] == pytest.approx(4.0)
    assert sim_df["order_qty"][1] == pytest.approx(6.0)
    assert sim_df["lost_sales"][1] == pytest.approx(2.0)
    assert sim_df["stockout_cost"][1] == pytest.approx(2.0 * 10.0 * 0.30)

    hier = aggregate_hierarchy(sim_df)
    store_row = hier.filter(pl.col("level") == "store").row(0, named=True)
    dept_row = hier.filter(pl.col("level") == "department").row(0, named=True)
    assert store_row["total_demand"] == pytest.approx(dept_row["total_demand"])
    assert store_row["fill_rate"] == pytest.approx(16.0 / 18.0)

def test_non_ml_baselines_snaive_and_erp_normal() -> None:
    df = pl.DataFrame(
        {
            "cat_id": ["FOODS"],
            "pred_p50": [7.0],
            "pred_p80": [10.0],
            "pred_p90": [14.0],
            "pred_p95": [16.0],
            "sales_rmean_7_s1": [2.0],
            "sales_rmean_28_s1": [1.5],
            "sales_rstd_28_s1": [1.0],
        }
    )
    sim_cfg = {
        "category_economics": {
            "FOODS": {"gross_margin_rate": 0.25, "weekly_holding_rate": 0.05}
        },
        "default_economics": {"gross_margin_rate": 0.30, "weekly_holding_rate": 0.03},
    }
    out = attach_economics_and_newsvendor(df, sim_cfg, lead_time_days=7)

    # Seasonal Naive = 7 * 2.0 = 14.0
    assert out["baseline_snaive"][0] == pytest.approx(14.0)

    # CR = 0.25 / 0.30 = 0.8333... -> z ~= 0.96742 -> 7*1.5 + 0.96742*sqrt(7)*1.0 ~= 13.0596
    assert out["baseline_erp_normal"][0] == pytest.approx(13.0596, rel=1e-3)

def test_aggregate_hierarchy_adds_all_stores_only_for_multi_store() -> None:
    single = pl.DataFrame(
        {
            "store_id": ["CA_1"],
            "cat_id": ["FOODS"],
            "dept_id": ["FOODS_1"],
            "policy": ["newsvendor"],
            "target_sales": [10.0],
            "units_sold": [9.0],
            "lost_sales": [1.0],
            "ending_inv": [0.0],
            "no_stockout": [0.0],
            "revenue": [45.0],
            "holding_cost": [2.0],
            "stockout_cost": [3.0],
            "total_cost": [5.0],
            "net_profit": [20.0],
        }
    )
    single_out = aggregate_hierarchy(single)
    assert "ALL_STORES" not in single_out["store_id"].to_list()

    multi = pl.concat(
        [
            single,
            single.with_columns(
                pl.lit("CA_2").alias("store_id"),
                pl.lit(1.0).alias("no_stockout"),
                pl.lit(0.0).alias("lost_sales"),
                pl.lit(10.0).alias("units_sold"),
            ),
        ],
        how="vertical",
    )
    multi_out = aggregate_hierarchy(multi)
    all_row = multi_out.filter(
        (pl.col("level") == "store") & (pl.col("store_id") == "ALL_STORES")
    ).row(0, named=True)
    assert all_row["total_cost"] == pytest.approx(10.0)
    assert all_row["net_profit"] == pytest.approx(40.0)
    assert all_row["cycle_service_level"] == pytest.approx(0.5)
    assert all_row["fill_rate"] == pytest.approx(19.0 / 20.0)