"""Public CSV schema and options for 天线罩透波角图压缩复核."""

TITLE = "天线罩透波角图压缩复核"
DIRECTION = "非线性降维"
METHOD = "RBF Kernel PCA"
PROJECT = {
    "id": "yangyang-radome-map",
    "title": TITLE,
    "direction": DIRECTION,
    "method": "RBF 核主成分与留出重建评估",
    "entities": "角扫记录、压缩批次、原图保留清单",
    "dataset_name": "yangyang-radome-map-demo",
}
COLUMNS = ("panel_id", "split", "azimuth_deg", "elevation_deg", "transmission_db")

PARAMETERS = {
    "n_components": {"label": "压缩维数", "type": "integer", "min": 1, "default": 3},
    "gamma": {"label": "RBF γ（dB⁻²）", "type": "number", "exclusive_min": 0, "default": 0.25},
    "inverse_alpha": {"label": "逆映射岭回归系数", "type": "number", "exclusive_min": 0, "default": 0.001},
    "rmse_limit_db": {"label": "整图 RMSE 保留阈值（dB）", "type": "number", "min": 0, "default": 0.18},
    "peak_limit_db": {"label": "单点绝对误差保留阈值（dB）", "type": "number", "min": 0, "default": 0.4},
}
EXAMPLE_OPTIONS = {key: field["default"] for key, field in PARAMETERS.items()}
