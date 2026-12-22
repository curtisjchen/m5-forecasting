from datetime import date, timedelta

import polars as pl
import pytest

from m5_forecasting.features.build import apply_feature_pipeline


def _make_sample_lf(n_days: int = 40) -> pl.LazyFrame:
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


def test_lag_28_and_disabled_step() -> None:
    cfg = {
        "horizon": 28,
        "steps": {
            "lags": {"windows": [28]},
            "rolling": {"shift": 28, "windows": [7]},
            "price": None,
            "calendar": {},
        },
    }
    df = apply_feature_pipeline(_make_sample_lf(40), cfg).collect()

    assert df["sales_lag_28"][28] == 1.0
    assert df["sales_lag_28"][27] is None
    assert "price_pct_change_7" not in df.columns
    assert "is_weekend" in df.columns


def test_rejects_leaky_lag_below_horizon() -> None:
    bad_cfg = {"horizon": 28, "steps": {"lags": {"windows": [7]}}}
    with pytest.raises(ValueError, match="Leakage risk"):
        apply_feature_pipeline(_make_sample_lf(40), bad_cfg)


def test_rejects_malformed_step_params() -> None:
    bad_cfg = {"horizon": 28, "steps": {"lags": [28]}}
    with pytest.raises(ValueError, match="Expected dict or None"):
        apply_feature_pipeline(_make_sample_lf(40), bad_cfg)


def test_rejects_unknown_feature_name() -> None:
    bad_cfg = {"horizon": 28, "steps": {"nonexistent_feature": {}}}
    with pytest.raises(KeyError, match="Unknown feature"):
        apply_feature_pipeline(_make_sample_lf(40), bad_cfg)