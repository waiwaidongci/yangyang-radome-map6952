"""Turn held-out reconstruction error into one review decision per panel."""

import numpy as np

from .records import Dataset


def review_panels(
    rows: Dataset,
    actual: np.ndarray,
    reconstructed: np.ndarray,
    baseline: np.ndarray,
    rmse_limit_db: float,
    peak_limit_db: float,
) -> list[dict]:
    """Apply strict upper limits to full-map RMSE and worst-angle absolute error."""
    residual = reconstructed - actual
    absolute_error = np.abs(residual)
    rmse = np.sqrt(np.mean(residual**2, axis=1))
    baseline_rmse = np.sqrt(np.mean((baseline - actual)**2, axis=1))
    items = []
    for index, panel in enumerate(rows.holdout):
        worst = int(np.argmax(absolute_error[index]))
        azimuth, elevation = rows.angles[worst]
        map_error = float(rmse[index])
        peak_error = float(absolute_error[index, worst])
        rmse_exceeded = map_error > rmse_limit_db
        peak_exceeded = peak_error > peak_limit_db
        retain = rmse_exceeded or peak_exceeded
        if rmse_exceeded and peak_exceeded:
            reason = "rmse_and_peak_limits"
        elif rmse_exceeded:
            reason = "rmse_limit"
        elif peak_exceeded:
            reason = "peak_limit"
        else:
            reason = "within_limits"
        items.append({
            "panel_id": panel.panel_id,
            "rmse_db": map_error,
            "baseline_rmse_db": float(baseline_rmse[index]),
            "peak_abs_error_db": peak_error,
            "worst_azimuth_deg": azimuth,
            "worst_elevation_deg": elevation,
            "retain_original": retain,
            "decision": "retain_original" if retain else "compressed_ok",
            "reason": reason,
        })
    return items
