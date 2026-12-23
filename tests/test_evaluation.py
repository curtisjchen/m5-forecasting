from datetime import date, timedelta

import polars as pl
import pytest

from m5_forecasting.evaluation.metrics import (
    compute_sku_scales_and_weights,
    compute_wrmsse,
    compute_wspl,
)


def test_wrmsse_and_wspl_exact_values_and_zero_variance_guard() -> None:
    # Build 14 days of history for 2 active SKUs + 1 zero-variance SKU
    start = date(2016, 3, 1)
    rows = []
    for day_idx in range(14):
        d = start + timedelta(days=day_idx)
        # SKU_A: week 1 target=10, week 2 target=14 -> 7-day naive diff = +4.0
        rows.append(
            {
                "id": "SKU_A",
                "date": d,
                "sales": 2.0,
                "sell_price": 5.0,
                "target_sales": 10.0 if day_idx < 7 else 14.0,
            }
        )
        # SKU_B: constant target=6 -> 7-day naive diff = 0.0 (must be safely excluded)
        rows.append(
            {
                "id": "SKU_B",
                "date": d,
                "sales": 1.0,
                "sell_price": 5.0,
                "target_sales": 6.0,
            }
        )
    history_df = pl.DataFrame(rows)
    scales_df = compute_sku_scales_and_weights(
        history_df, lead_time_days=7, weight_window_days=28
    )

    # Evaluate 1 cycle: SKU_A has error = 2.0 vs naive scale = 4.0 -> RMSSE = 0.5
    eval_df = pl.DataFrame(
        {
            "id": ["SKU_A", "SKU_B"],
            "date": [date(2016, 3, 22), date(2016, 3, 22)],
            "target_sales": [14.0, 6.0],
            "pred_mean": [12.0, 6.0],
            "pred_p50": [12.0, 6.0],
            "pred_p90": [16.0, 6.0],
        }
    )

    pt = compute_wrmsse(eval_df, scales_df, pred_col="pred_mean")
    assert pt["wrmsse"] == pytest.approx(0.5)
    assert pt["n_skus_scored"] == 1.0

    # Pinball(p50, err=+2) = 1.0; Pinball(p90, err=-2) = 0.2 -> avg = 0.6; SPL = 0.6 / 4.0 = 0.15
    prob = compute_wspl(
        eval_df,
        scales_df,
        quantile_grid=[(0.50, "pred_p50"), (0.90, "pred_p90")],
    )
    assert prob["wspl"] == pytest.approx(0.15)
    assert prob["n_skus_scored"] == 1.0