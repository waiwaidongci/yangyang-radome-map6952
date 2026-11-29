"""Validate CSV rows and assemble complete, consistently ordered panel maps."""

from dataclasses import dataclass
from math import isfinite

from .spec import COLUMNS

Angle = tuple[float, float]


@dataclass(frozen=True, slots=True)
class PanelMap:
    panel_id: str
    transmission_db: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Dataset:
    angles: tuple[Angle, ...]
    train: tuple[PanelMap, ...]
    holdout: tuple[PanelMap, ...]


def _number(row: dict[str, str], column: str, line: int) -> float:
    try:
        value = float(row[column])
    except ValueError:
        raise ValueError(f"第 {line} 行 {column} 必须是数值。") from None
    if not isfinite(value):
        raise ValueError(f"第 {line} 行 {column} 必须是有限数。")
    return value


def parse_rows(raw_rows: list[dict[str, str]]) -> Dataset:
    """Accept train/holdout splits with identical angle keys across all panels."""
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("至少需要一行 CSV 数据。")

    columns = set(COLUMNS)
    splits: dict[str, str] = {}
    scans: dict[str, dict[Angle, float]] = {}
    for line, row in enumerate(raw_rows, start=2):
        if not isinstance(row, dict) or row.keys() != columns:
            raise ValueError(f"第 {line} 行必须包含且仅包含列 {', '.join(COLUMNS)}。")
        if any(not isinstance(row[key], str) for key in COLUMNS):
            raise ValueError(f"第 {line} 行的 CSV 字段必须是字符串。")

        panel_id = row["panel_id"].strip()
        if not panel_id:
            raise ValueError(f"第 {line} 行 panel_id 不能为空。")
        split = row["split"].strip()
        if split not in ("train", "holdout"):
            raise ValueError(f"第 {line} 行 split 必须是 train 或 holdout。")
        if splits.setdefault(panel_id, split) != split:
            raise ValueError(f"面板 {panel_id} 同时出现在训练集和留出集。")

        azimuth = _number(row, "azimuth_deg", line)
        elevation = _number(row, "elevation_deg", line)
        if not -180 <= azimuth <= 180 or not -90 <= elevation <= 90:
            raise ValueError(f"第 {line} 行方位角须在 ±180° 内，仰角须在 ±90° 内。")
        angle = (azimuth, elevation)
        scan = scans.setdefault(panel_id, {})
        if angle in scan:
            raise ValueError(f"第 {line} 行面板 {panel_id} 的角度 {angle} 重复。")
        scan[angle] = _number(row, "transmission_db", line)

    panel_ids = sorted(scans)
    reference_panel = panel_ids[0]
    reference_grid = scans[reference_panel].keys()
    if len(reference_grid) < 2:
        raise ValueError("每块面板至少需要两个角度坐标。")
    angles = tuple(sorted(reference_grid))
    panels: dict[str, list[PanelMap]] = {"train": [], "holdout": []}
    for panel_id in panel_ids:
        scan = scans[panel_id]
        if scan.keys() != reference_grid:
            raise ValueError(f"面板 {panel_id} 与面板 {reference_panel} 的角度坐标不一致。")
        panels[splits[panel_id]].append(PanelMap(panel_id, tuple(scan[angle] for angle in angles)))
    if len(panels["train"]) < 2 or not panels["holdout"]:
        raise ValueError("至少需要两块独立训练面板和一块留出面板。")
    return Dataset(angles, tuple(panels["train"]), tuple(panels["holdout"]))
