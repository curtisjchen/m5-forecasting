from datetime import date, timedelta

import polars as pl
import pytest

from m5_forecasting.features.build import (
    add_cross_store_features,
    add_snap_features,
    apply_feature_pipeline,
)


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

def test_add_snap_features_matches_each_state_schedule() -> None:
    start = date(2016, 4, 1)
    rows = []
    for i in range(7):
        d = start + timedelta(days=i)
        rows.append(
            {
                "id": "ITEM_CA",
                "state_id": "CA",
                "date": d,
                "snap_CA": 1 if i < 2 else 0,
                "snap_TX": 0,
                "snap_WI": 1,
            }
        )
        rows.append(
            {
                "id": "ITEM_TX",
                "state_id": "TX",
                "date": d,
                "snap_CA": 1,
                "snap_TX": 1 if i < 4 else 0,
                "snap_WI": 0,
            }
        )

    out = add_snap_features(pl.DataFrame(rows).lazy(), lead_time_days=7).collect()
    ca_day0 = out.filter((pl.col("id") == "ITEM_CA") & (pl.col("date") == start)).row(
        0, named=True
    )
    tx_day0 = out.filter((pl.col("id") == "ITEM_TX") & (pl.col("date") == start)).row(
        0, named=True
    )
    assert ca_day0["is_snap_day"] == 1
    assert ca_day0["lt_snap_days"] == 2
    assert tx_day0["is_snap_day"] == 1
    assert tx_day0["lt_snap_days"] == 4


def test_add_cross_store_features_by_state_isolates_states() -> None:
    df = pl.DataFrame(
        {
            "item_id": ["SKU_1"] * 4,
            "state_id": ["CA", "CA", "TX", "TX"],
            "store_id": ["CA_1", "CA_2", "TX_1", "TX_2"],
            "date": [date(2016, 4, 1)] * 4,
            "sales_rmean_7_s1": [10.0, 20.0, 100.0, 200.0],
            "sales_rmean_28_s1": [10.0, 20.0, 100.0, 200.0],
            "sell_price": [2.0, 2.0, 4.0, 6.0],
        }
    )
    out = add_cross_store_features(df.lazy(), by_state=True).collect()
    ca1 = out.filter(pl.col("store_id") == "CA_1").row(0, named=True)
    tx1 = out.filter(pl.col("store_id") == "TX_1").row(0, named=True)

    # CA_1 only sees CA_2 (20.0), not TX stores (100/200)
    assert ca1["item_peer_rmean_7_s1"] == pytest.approx(20.0)
    assert tx1["item_peer_rmean_7_s1"] == pytest.approx(200.0)
    assert tx1["price_rel_state"] == pytest.approx(4.0 / 5.0)