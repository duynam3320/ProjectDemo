"""
File cấu hình cho hệ thống dự đoán nguy cơ cháy rừng
"""

import os
from pathlib import Path

# Đường dẫn cơ bản
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Cấu hình dữ liệu MODIS
MODIS_CONFIG = {
    "data_path": str(DATA_DIR),
    "file_pattern": "*.shp",
    "sequence_length": 30,
    "grid_size": 0.1,
    "time_window": 7
}

# Cấu hình mô hình LSTM
LSTM_CONFIG = {
    "sequence_length": 30,
    "n_features": 13,
    "lstm_units": [64, 32],
    "dropout_rate": 0.2,
    "epochs": 100,
    "batch_size": 32,
    "validation_split": 0.2,
    "learning_rate": 0.001
}

# Cấu hình API
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "title": "Fire Risk Prediction API",
    "description": "API dự đoán nguy cơ cháy rừng sử dụng LSTM",
    "version": "1.0.0"
}

# Cấu hình dashboard
DASHBOARD_CONFIG = {
    "title": "🔥 Fire Risk Dashboard",
    "map_center": [10.8231, 106.6297],  # Tọa độ trung tâm Việt Nam
    "map_zoom": 6,
    "update_interval": 300,  # 5 phút
    "max_fire_points": 1000
}

# Cấu hình logging
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": str(LOGS_DIR / "fire_risk_system.log")
}

# Cấu hình risk levels
RISK_LEVELS = {
    "low": {"threshold": 0.3, "color": "green", "label": "Thấp"},
    "medium": {"threshold": 0.6, "color": "yellow", "label": "Trung bình"},
    "high": {"threshold": 0.8, "color": "orange", "label": "Cao"},
    "very_high": {"threshold": 1.0, "color": "red", "label": "Rất cao"}
}

# Cấu hình features
FEATURE_COLUMNS = [
    'fire_count', 'avg_confidence', 'avg_frp', 'max_frp', 'total_frp',
    'fire_count_lag_1', 'fire_count_lag_7', 'avg_frp_lag_1',
    'fire_count_rolling_7', 'fire_count_rolling_std_7',
    'month', 'day_of_year', 'is_weekend'
]

# Cấu hình thời tiết (nếu có)
WEATHER_CONFIG = {
    "api_key": os.getenv("WEATHER_API_KEY", ""),
    "base_url": "https://api.openweathermap.org/data/2.5",
    "update_interval": 3600  # 1 giờ
}

# Cấu hình database (nếu sử dụng)
DATABASE_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", 5432)),
    "database": os.getenv("DB_NAME", "fire_risk"),
    "username": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", "")
}

# Cấu hình email alerts (nếu có)
EMAIL_CONFIG = {
    "smtp_server": os.getenv("SMTP_SERVER", "smtp.gmail.com"),
    "smtp_port": int(os.getenv("SMTP_PORT", 587)),
    "username": os.getenv("EMAIL_USER", ""),
    "password": os.getenv("EMAIL_PASSWORD", ""),
    "recipients": os.getenv("EMAIL_RECIPIENTS", "").split(",")
}

# Tạo thư mục nếu chưa có
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR, OUTPUTS_DIR]:
    directory.mkdir(exist_ok=True)
