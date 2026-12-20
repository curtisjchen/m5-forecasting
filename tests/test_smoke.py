import lightgbm as lgb
import polars as pl
import streamlit as st

import m5_forecasting


def test_environment_smoke() -> None:
    df = pl.DataFrame({"item_id": ["FOODS_1_001"], "sales": [5]})
    assert df.height == 1
    assert hasattr(lgb, "LGBMRegressor")
    assert hasattr(st, "set_page_config")
    assert m5_forecasting is not None