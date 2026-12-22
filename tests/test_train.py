from datetime import date, timedelta

import numpy as np
import pytest

from m5_forecasting.models.train import (
    compute_point_metrics,
    empirical_coverage,
    enforce_non_crossing,
    generate_rolling_splits,
    pinball_loss,
)


def test_purged_rolling_splits_prevent_target_overlap() -> None:
    max_date = date(2016, 5, 16)
    lead_time_days = 7
    folds, lockbox_start, lockbox_end = generate_rolling_splits(
        max_date,
        test_days=28,
        n_folds=4,
        val_days=28,
        step_days=90,
        lead_time_days=lead_time_days,
        train_days=365,
    )

    assert len(folds) == 4
    assert lockbox_start == date(2016, 4, 19)
    assert lockbox_end == date(2016, 5, 16)

    for idx, split in enumerate(folds):
        assert split.fold == idx + 1
        # A training row's 7-day target ends on train_end + (lead_time_days - 1)
        last_train_target_day = split.train_end + timedelta(days=lead_time_days - 1)
        assert last_train_target_day < split.val_start

        last_val_target_day = split.val_end + timedelta(days=lead_time_days - 1)
        assert last_val_target_day < lockbox_start

        if idx > 0:
            assert folds[idx - 1].val_end < split.val_start


def test_rolling_splits_rejects_overlapping_folds() -> None:
    with pytest.raises(ValueError, match="prevent overlapping validation folds"):
        generate_rolling_splits(
            date(2016, 5, 16),
            test_days=28,
            n_folds=4,
            val_days=28,
            step_days=14,
            lead_time_days=7,
        )


def test_pinball_loss_coverage_and_non_crossing() -> None:
    y_true = np.array([10.0, 6.0])
    y_pred_p90 = np.array([6.0, 10.0])

    # Row 0 under-pred by 4 -> 0.9 * 4 = 3.6; Row 1 over-pred by 4 -> 0.1 * 4 = 0.4
    assert np.isclose(pinball_loss(y_true, y_pred_p90, alpha=0.90), 2.0)
    assert np.isclose(empirical_coverage(y_true, y_pred_p90), 0.5)

    crossed = np.array([[5.0, 4.5, 8.0, 7.8], [1.0, 2.0, 3.0, 4.0]])
    fixed, rate = enforce_non_crossing(crossed)
    assert np.isclose(rate, 0.5)
    assert np.all(np.diff(fixed, axis=1) >= 0.0)


def test_compute_point_metrics_handles_zero_sales() -> None:
    y_true = np.array([0.0, 2.0, 8.0])
    y_pred = np.array([1.0, 2.0, 6.0])

    metrics = compute_point_metrics(y_true, y_pred)
    assert np.isclose(metrics["mae"], 1.0)
    assert np.isclose(metrics["wape"], 0.3)
    assert np.isclose(metrics["bias"], -0.1)