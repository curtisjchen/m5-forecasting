from datetime import date

import numpy as np
import pytest

from m5_forecasting.models.train import compute_metrics, generate_rolling_splits


def test_rolling_splits_respect_chronology_and_lockbox_barrier() -> None:
    max_date = date(2016, 5, 22)
    folds, lockbox_start, lockbox_end = generate_rolling_splits(
        max_date,
        test_days=28,
        n_folds=4,
        val_days=28,
        step_days=90,
        train_days=365,
    )

    assert len(folds) == 4
    assert lockbox_start == date(2016, 4, 25)
    assert lockbox_end == date(2016, 5, 22)

    for idx, split in enumerate(folds):
        assert split.fold == idx + 1
        assert split.train_start is not None
        assert split.train_start < split.train_end < split.val_start <= split.val_end
        assert split.val_end < lockbox_start
        if idx > 0:
            assert folds[idx - 1].val_end < split.val_start


def test_rolling_splits_rejects_overlapping_folds() -> None:
    with pytest.raises(ValueError, match="prevent overlapping validation folds"):
        generate_rolling_splits(
            date(2016, 5, 22),
            test_days=28,
            n_folds=4,
            val_days=28,
            step_days=14,
        )


def test_compute_metrics_handles_zero_sales_days() -> None:
    y_true = np.array([0.0, 2.0, 8.0])
    y_pred = np.array([1.0, 2.0, 6.0])

    metrics = compute_metrics(y_true, y_pred)

    assert np.isclose(metrics["mae"], 1.0)
    assert np.isclose(metrics["wape"], 0.3)
    assert np.isclose(metrics["bias"], -0.1)