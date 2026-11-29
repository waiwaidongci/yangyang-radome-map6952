"""Deterministic synthetic scans of covers for civilian communications panels."""

from math import cos, exp, sin

from .spec import COLUMNS

AZIMUTHS = (-50, -25, 0, 25, 50)
ELEVATIONS = (-30, -15, 0, 15, 30)


def demo_rows() -> list[dict[str, str]]:
    """Return 16 training scans and five held-out scans on a shared 5×5 grid."""
    training = [
        (f"COMM-T{index + 1:02d}", "train", -1.35 + index * 0.18, (index % 4 - 1.5) * 0.17)
        for index in range(16)
    ]
    holdout = [
        ("COMM-H01", "holdout", -0.90, 0.12),
        ("COMM-H02", "holdout", 0.05, -0.12),
        ("COMM-H03", "holdout", 0.98, 0.06),
        ("COMM-H04", "holdout", -0.45, 0.05),
        ("COMM-H05", "holdout", 0.64, -0.06),
    ]
    rows = []
    for panel_id, split, profile, tilt in training + holdout:
        for azimuth in AZIMUTHS:
            for elevation in ELEVATIONS:
                x, y = azimuth / 50, elevation / 30
                loss = (
                    0.55 + 0.27 * x**2 + 0.20 * y**2
                    + 0.78 * exp(-2.8 * ((x - 0.52 * profile)**2 + (y + 0.28 * sin(2 * profile))**2))
                    + 0.24 * cos(1.9 * profile + 1.6 * y) * (0.8 + 0.2 * x)
                    + tilt * (0.5 + 0.4 * x * y)
                )
                if panel_id == "COMM-H04" and (azimuth, elevation) == (25, -15):
                    loss += 0.66
                if panel_id == "COMM-H05":
                    loss += 0.46 + 0.09 * x
                values = (panel_id, split, str(azimuth), str(elevation), f"{-loss:.5f}")
                rows.append(dict(zip(COLUMNS, values)))
    return rows
