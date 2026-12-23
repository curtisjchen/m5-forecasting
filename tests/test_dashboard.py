from datetime import date

import polars as pl
import pytest

from m5_forecasting.app.dashboard import (
    build_frontier_chart,
    filter_hierarchy_scope,
    run_live_scenario,
)


def test_filter_hierarchy_scope_and_live_scenario() -> None:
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
            "target_sales": [8.0, 12.0],
            "pred_mean": [9.0, 9.0],
            "pred_p50": [8.0, 8.0],
            "pred_p80": [10.0, 10.0],
            "pred_p90": [12.0, 12.0],
            "pred_p95": [14.0, 14.0],
        }
    )

    hier = run_live_scenario(
        cycles_df,
        policies=["pred_mean", "newsvendor"],
        category_economics={
            "FOODS": {"gross_margin_rate": 0.40, "weekly_holding_rate": 0.05}
        },
        default_economics={"gross_margin_rate": 0.30, "weekly_holding_rate": 0.03},
    )

    store_scope = filter_hierarchy_scope(hier, level="store", store_id="CA_1")
    dept_scope = filter_hierarchy_scope(
        hier,
        level="department",
        store_id="CA_1",
        cat_id="FOODS",
        dept_id="FOODS_1",
    )

    assert store_scope.height == 2
    assert dept_scope.height == 2
    assert store_scope["total_cost"].min() == pytest.approx(dept_scope["total_cost"].min())

def test_build_frontier_chart_handles_negative_net_profit() -> None:
    df = pl.DataFrame(
        {
            "policy": ["newsvendor", "pred_p95"],
            "holding_cost": [5000.0, 18000.0],
            "fill_rate": [0.96, 0.985],
            "net_profit": [12500.0, -8249.43],
        }
    )
    fig = build_frontier_chart(df, "ALL_STORES / HOBBIES")
    assert len(fig.data) == 2