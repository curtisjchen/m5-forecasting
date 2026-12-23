from pathlib import Path

from m5_forecasting.config import load_config, parse_config_arg


def test_load_config_extends_and_deep_merges(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        "paths:\n"
        "  raw_dir: data/raw\n"
        "  artifacts_dir: artifacts\n"
        "training:\n"
        "  lead_time_days: 7\n"
        "  feature_cols: [a, b]\n",
        encoding="utf-8",
    )
    child = tmp_path / "ca_all.yaml"
    child.write_text(
        "extends: base.yaml\n"
        "paths:\n"
        "  artifacts_dir: artifacts/ca_all\n"
        "training:\n"
        "  feature_cols: [a, b, c]\n",
        encoding="utf-8",
    )

    cfg = load_config(child)
    assert cfg["paths"]["raw_dir"] == "data/raw"
    assert cfg["paths"]["artifacts_dir"] == "artifacts/ca_all"
    assert cfg["training"]["lead_time_days"] == 7
    assert cfg["training"]["feature_cols"] == ["a", "b", "c"]
    assert "extends" not in cfg


def test_parse_config_arg() -> None:
    assert parse_config_arg([]) == Path("configs/base.yaml")
    assert parse_config_arg(["--config", "configs/ca_all.yaml"]) == Path(
        "configs/ca_all.yaml"
    )

def test_load_config_appends_extra_feature_cols(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        "training:\n"
        "  categorical_cols: [item_id]\n"
        "  feature_cols: [item_id, sales_lag_1]\n",
        encoding="utf-8",
    )
    child = tmp_path / "ca_all.yaml"
    child.write_text(
        "extends: base.yaml\n"
        "training:\n"
        "  extra_categorical_cols: [store_id]\n"
        "  extra_feature_cols: [store_id, item_peer_rmean_7_s1, sales_lag_1]\n",
        encoding="utf-8",
    )

    cfg = load_config(child)
    assert cfg["training"]["categorical_cols"] == ["item_id", "store_id"]
    assert cfg["training"]["feature_cols"] == [
        "item_id",
        "sales_lag_1",
        "store_id",
        "item_peer_rmean_7_s1",
    ]
    assert "extra_feature_cols" not in cfg["training"]

def test_load_config_excludes_feature_cols(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        "training:\n  feature_cols: [item_id, snap_CA, sales_lag_1]\n",
        encoding="utf-8",
    )
    child = tmp_path / "all_stores.yaml"
    child.write_text(
        "extends: base.yaml\n"
        "training:\n"
        "  exclude_feature_cols: [snap_CA]\n"
        "  extra_feature_cols: [is_snap_day, lt_snap_days]\n",
        encoding="utf-8",
    )

    cfg = load_config(child)
    assert cfg["training"]["feature_cols"] == [
        "item_id",
        "sales_lag_1",
        "is_snap_day",
        "lt_snap_days",
    ]