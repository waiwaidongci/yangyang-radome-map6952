"""Validate runtime options, evaluate held-out maps, and assemble a JSON report."""

from math import isfinite
from statistics import median

import numpy as np

from .decisions import review_panels
from .fitting import reconstruct
from .records import Dataset
from .spec import DIRECTION, METHOD, PARAMETERS, TITLE


def _validated_options(options: dict, max_components: int) -> dict:
    if not isinstance(options, dict):
        raise ValueError("运行参数必须是对象。")
    unknown = options.keys() - PARAMETERS.keys()
    if unknown:
        raise ValueError(f"未知运行参数：{', '.join(sorted(map(str, unknown)))}。")

    values = {}
    for key, parameter in PARAMETERS.items():
        value = options.get(key, parameter["default"])
        if key == "n_components":
            if type(value) is not int or not parameter["min"] <= value <= max_components:
                raise ValueError(f"n_components 必须是 1 到 {max_components} 之间的整数。")
        else:
            if type(value) not in (int, float):
                raise ValueError(f"{key} 必须是有限数。")
            try:
                value = float(value)
            except OverflowError:
                raise ValueError(f"{key} 必须是有限数。") from None
            if not isfinite(value):
                raise ValueError(f"{key} 必须是有限数。")
            if "exclusive_min" in parameter and value <= parameter["exclusive_min"]:
                raise ValueError(f"{key} 必须大于零。")
            if "min" in parameter and value < parameter["min"]:
                raise ValueError(f"{key} 不能小于零。")
        values[key] = value
    return values


def analyze(rows: Dataset, options: dict) -> dict:
    """Return finite native JSON metrics, held-out panel decisions, and method details."""
    if not isinstance(rows, Dataset):
        raise ValueError("分析输入必须由 parse_rows 生成。")
    original_width = len(rows.angles)
    max_components = min(len(rows.train) - 1, original_width - 1)
    settings = _validated_options(options, max_components)
    width = settings["n_components"]
    train = np.asarray([panel.transmission_db for panel in rows.train], dtype=float)
    holdout = np.asarray([panel.transmission_db for panel in rows.holdout], dtype=float)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            reconstructed, baseline = reconstruct(
                train, holdout, width, settings["gamma"], settings["inverse_alpha"]
            )
            if not np.isfinite(reconstructed).all() or not np.isfinite(baseline).all():
                raise ValueError("重建结果必须为有限数。")
            items = review_panels(
                rows, holdout, reconstructed, baseline,
                settings["rmse_limit_db"], settings["peak_limit_db"],
            )
    except (FloatingPointError, np.linalg.LinAlgError) as error:
        raise ValueError("数据或参数导致数值计算失败，请检查数值范围及拟合参数。") from error

    median_error = median(item["rmse_db"] for item in items)
    baseline_median = median(item["baseline_rmse_db"] for item in items)
    return {
        "metrics": {
            "train_panel_count": len(rows.train),
            "holdout_panel_count": len(rows.holdout),
            "original_width": original_width,
            "compressed_width": width,
            "width_reduction_pct": 100 * (original_width - width) / original_width,
            "median_rmse_db": median_error,
            "baseline_median_rmse_db": baseline_median,
            "median_rmse_delta_db": median_error - baseline_median,
            "retain_original_count": sum(item["retain_original"] for item in items),
        },
        "items": items,
        "details": {
            "title": TITLE,
            "direction": DIRECTION,
            "method": METHOD,
            "baseline": "Linear PCA",
            "inverse_mapping": "在训练面板的压缩向量上以高斯核岭回归拟合近似逆映射。",
            "options": settings,
            "angle_order": [list(angle) for angle in rows.angles],
            "fit_scope": "仅使用 train 面板拟合正向模型、逆映射和同维数基线。",
            "error_definition": "先按面板对所有角度的 dB 残差计算 RMSE，再取留出面板 RMSE 的中位数。",
            "retention_rule": "整图 RMSE 或单点绝对误差严格超过对应阈值即保留原图。",
            "width_unit": "每块面板的数值个数，独立于共享模型的存储开销。",
        },
    }
