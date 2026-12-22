from datetime import date, timedelta

import polars as pl
import pytest

from m5_forecasting.features.build import apply_feature_pipeline


def _make_sample_lf(n_days: int = 20) -> pl.LazyFrame:
    start = date(2024, 1, 1)
    return pl.DataFrame(
        {
            "id": ["ITEM_1_CA_1"] * n_days,
            "date": [start + timedelta(days=i) for i in range(n_days)],
            "sales": list(range(1, n_days + 1)),
            "sell_price": [10.0] * n_days,
            "wday": [(i % 7) + 1 for i in range(n_days)],
            "event_name_1": [None] * n_days,
        }
    ).lazy()


def test_lead_time_target_short_lags_and_covariates() -> None:
    cfg = {
        "lead_time_days": 7,
        "steps": {
            "lags": {"windows": [1, 7]},
            "rolling": {"shift": 1, "windows": [7]},
            "price": None,
            "calendar": {},
            "lead_time_covariates": {},
        },
    }
    df = apply_feature_pipeline(_make_sample_lf(20), cfg).collect()

    # Day 0 target = sum(1..7) = 28.0; last 6 days have incomplete 7-day targets
    assert df["target_sales"][0] == 28.0
    assert df["target_sales"][13] == float(sum(range(14, 21)))
    assert df["target_sales"][14] is None

    # Day 7 sees Day 6's sales (= 7.0) as lag_1 and Day 0's sales (= 1.0) as lag_7
    assert df["sales_lag_1"][7] == 7.0
    assert df["sales_lag_7"][7] == 1.0
    assert df["lt_weekend_days"][0] == 2
    assert "price_pct_change_7" not in df.columns


def test_rejects_zero_lag_leakage() -> None:
    bad_cfg = {"lead_time_days": 7, "steps": {"lags": {"windows": [0]}}}
    with pytest.raises(ValueError, match="Leakage risk"):
        apply_feature_pipeline(_make_sample_lf(20), bad_cfg)


def test_rejects_malformed_step_params() -> None:
    bad_cfg = {"lead_time_days": 7, "steps": {"lags": [1]}}
    with pytest.raises(ValueError, match="Expected dict or None"):
        apply_feature_pipeline(_make_sample_lf(20), bad_cfg)


def test_rejects_unknown_feature_name() -> None:
    bad_cfg = {"lead_time_days": 7, "steps": {"nonexistent_feature": {}}}
    with pytest.raises(KeyError, match="Unknown feature"):
        apply_feature_pipeline(_make_sample_lf(20), bad_cfg)