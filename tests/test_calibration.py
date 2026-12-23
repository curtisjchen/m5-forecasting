import numpy as np

from m5_forecasting.models.calibration import apply_cqr_offsets, fit_cqr_offsets


def test_cqr_fixes_undercoverage_and_preserves_monotonicity() -> None:
    rng = np.random.default_rng(42)
    n = 1000
    pred_mean = rng.uniform(1.0, 20.0, size=n)
    # True demand is systematically higher than raw forecasts (under-coverage)
    y_cal = pred_mean + rng.normal(loc=2.0, scale=1.5, size=n).clip(min=0.0)

    q_cal = {
        0.50: pred_mean,
        0.80: pred_mean + 0.5,
        0.90: pred_mean + 1.0,
        0.95: pred_mean + 1.2,
    }

    offsets = fit_cqr_offsets(
        y_cal=y_cal, q_preds_cal=q_cal, pred_mean_cal=pred_mean, mode="scaled"
    )
    calibrated = apply_cqr_offsets(
        q_preds=q_cal, offsets=offsets, pred_mean=pred_mean, mode="scaled"
    )

    # Empirical coverage on calibration set must meet or exceed nominal alpha
    assert float(np.mean(y_cal <= calibrated[0.80])) >= 0.80
    assert float(np.mean(y_cal <= calibrated[0.90])) >= 0.90
    assert float(np.mean(y_cal <= calibrated[0.95])) >= 0.95

    # Non-crossing must hold everywhere
    assert np.all(calibrated[0.50] <= calibrated[0.80])
    assert np.all(calibrated[0.80] <= calibrated[0.90])
    assert np.all(calibrated[0.90] <= calibrated[0.95])