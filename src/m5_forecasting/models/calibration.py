import math

import numpy as np


def _compute_scales(pred_mean: np.ndarray | None, n_rows: int, mode: str) -> np.ndarray:
    """Compute per-row scaling factors for additive or scaled CQR."""
    if mode == "additive":
        return np.ones(n_rows, dtype=np.float64)
    if mode == "scaled":
        if pred_mean is None:
            raise ValueError("pred_mean is required when calibration mode is 'scaled'.")
        return np.maximum(pred_mean.astype(np.float64), 0.0) + 1.0
    raise ValueError(f"Unsupported CQR mode: {mode!r}. Use 'additive' or 'scaled'.")


def fit_cqr_offsets(
    y_cal: np.ndarray,
    q_preds_cal: dict[float, np.ndarray],
    *,
    pred_mean_cal: np.ndarray | None = None,
    mode: str = "scaled",
) -> dict[float, float]:
    """Fit one-sided conformal offsets on held-out calibration predictions."""
    y_arr = y_cal.astype(np.float64)
    n = len(y_arr)
    if n == 0:
        raise ValueError("Calibration set cannot be empty.")

    scales = _compute_scales(pred_mean_cal, n_rows=n, mode=mode)
    offsets: dict[float, float] = {}

    for alpha, q_pred in sorted(q_preds_cal.items()):
        scores = (y_arr - q_pred.astype(np.float64)) / scales
        q_level = min(1.0, math.ceil((n + 1) * alpha) / n)
        offsets[float(alpha)] = float(np.quantile(scores, q_level, method="higher"))

    return offsets


def apply_cqr_offsets(
    q_preds: dict[float, np.ndarray],
    offsets: dict[float, float],
    *,
    pred_mean: np.ndarray | None = None,
    mode: str = "scaled",
) -> dict[float, np.ndarray]:
    """Apply fitted CQR offsets to new quantile forecasts and enforce non-crossing."""
    sorted_alphas = sorted(q_preds.keys())
    n = len(q_preds[sorted_alphas[0]])
    scales = _compute_scales(pred_mean, n_rows=n, mode=mode)

    adjusted_cols = []
    for alpha in sorted_alphas:
        raw = q_preds[alpha].astype(np.float64)
        shifted = np.maximum(0.0, raw + offsets[float(alpha)] * scales)
        adjusted_cols.append(shifted)

    # Enforce monotonic ordering across quantiles (P50 <= P80 <= P90 <= P95)
    q_matrix = np.column_stack(adjusted_cols)
    q_matrix = np.maximum.accumulate(q_matrix, axis=1)

    return {
        alpha: q_matrix[:, idx].astype(np.float32)
        for idx, alpha in enumerate(sorted_alphas)
    }