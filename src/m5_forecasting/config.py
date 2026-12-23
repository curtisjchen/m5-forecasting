import argparse
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dict into base dict (lists and scalars replace)."""
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _merge_extra_lists(cfg: dict[str, Any]) -> dict[str, Any]:
    """Append optional extra_*_cols and remove exclude_feature_cols without duplicates."""
    train_cfg = cfg.get("training")
    if not isinstance(train_cfg, dict):
        return cfg

    for base_key, extra_key in (
        ("feature_cols", "extra_feature_cols"),
        ("categorical_cols", "extra_categorical_cols"),
    ):
        extras = train_cfg.pop(extra_key, None)
        if extras:
            base_list = list(train_cfg.get(base_key, []))
            for col in extras:
                if col not in base_list:
                    base_list.append(col)
            train_cfg[base_key] = base_list

    excludes = set(train_cfg.pop("exclude_feature_cols", None) or [])
    if excludes and "feature_cols" in train_cfg:
        train_cfg["feature_cols"] = [
            col for col in train_cfg["feature_cols"] if col not in excludes
        ]
    return cfg


def load_config(config_path: Path) -> dict[str, Any]:
    """Load a YAML config, recursively resolving optional `extends` base profiles."""
    with config_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    parent_rel = raw.pop("extends", None)
    if parent_rel is None:
        return _merge_extra_lists(raw)

    parent_path = (config_path.parent / parent_rel).resolve()
    parent_cfg = load_config(parent_path)
    return _merge_extra_lists(deep_merge(parent_cfg, raw))


def parse_config_arg(
    argv: list[str] | None = None, default: str = "configs/base.yaml"
) -> Path:
    """Parse --config / -c CLI argument for pipeline entrypoints."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path(default),
        help="Path to YAML config profile (default: configs/base.yaml)",
    )
    args = parser.parse_args(argv)
    return args.config