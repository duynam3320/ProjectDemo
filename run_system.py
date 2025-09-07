"""
Script chính để chạy hệ thống dự đoán nguy cơ cháy rừng
"""

import os
import sys
import logging
import argparse
from datetime import datetime

# Thêm path để import modules
sys.path.append('src')

from data_processing.modis_processor import MODISProcessor
from models.lstm_fire_model import LSTMFirePredictor
from models.train_lstm import main as train_model
from api.main import app
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_directories():
    """Tạo các thư mục cần thiết"""
    directories = [
        "data",
        "models", 
        "logs",
        "outputs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Đã tạo thư mục: {directory}")

def check_data_availability(data_path: str) -> bool:
    """Kiểm tra dữ liệu MODIS có sẵn không"""
    if not os.path.exists(data_path):
        logger.warning(f"Thư mục dữ liệu không tồn tại: {data_path}")
        return False
    
    # Tìm file shapefile
    shapefile_found = False
    for file in os.listdir(data_path):
        if file.endswith('.shp'):
            shapefile_found = True
            break
    
    if not shapefile_found:
        logger.warning("Không tìm thấy file shapefile MODIS")
        return False
    
    logger.info("Dữ liệu MODIS đã sẵn sàng")
    return True

def create_sample_data():
    """Tạo dữ liệu mẫu nếu không có dữ liệu thật"""
    logger.info("Tạo dữ liệu mẫu...")
    
    import pandas as pd
    import numpy as np
    from datetime import datetime, timedelta
    import geopandas as gpd
    from shapely.geometry import Point
    
    # Tạo dữ liệu mẫu
    np.random.seed(42)
    n_points = 1000
    
    # Tọa độ Đông Nam Á
    lats = np.random.uniform(5, 25, n_points)
    lons = np.random.uniform(95, 120, n_points)
    
    # Tạo dates
    start_date = datetime.now() - timedelta(days=365)
    dates = [start_date + timedelta(days=np.random.randint(0, 365)) for _ in range(n_points)]
    
    # Tạo features
    confidence_levels = np.random.uniform(0.1, 1.0, n_points)
    frp_values = np.random.exponential(10, n_points)
    
    # Tạo GeoDataFrame
    geometry = [Point(lon, lat) for lon, lat in zip(lons, lats)]
    
    gdf = gpd.GeoDataFrame({
        'ACQ_DATE': [d.strftime('%Y-%m-%d') for d in dates],
        'ACQ_TIME': [f"{np.random.randint(0, 24):02d}{np.random.randint(0, 60):02d}" for _ in range(n_points)],
        'CONFIDENCE': confidence_levels,
        'FRP': frp_values,
        'geometry': geometry
    })
    
    # Lưu dữ liệu mẫu
    sample_path = "data/sample_modis_data.shp"
    gdf.to_file(sample_path)
    
    logger.info(f"Đã tạo dữ liệu mẫu tại: {sample_path}")
    return True

def train_model_if_needed():
    """Huấn luyện mô hình nếu chưa có"""
    model_path = "models/lstm_fire_model.h5"
    
    if not os.path.exists(model_path):
        logger.info("Mô hình chưa tồn tại, bắt đầu huấn luyện...")
        try:
            train_model()
            logger.info("Hoàn thành huấn luyện mô hình")
        except Exception as e:
            logger.error(f"Lỗi khi huấn luyện mô hình: {e}")
            return False
    else:
        logger.info("Mô hình đã tồn tại")
    
    return True

def run_dashboard(host: str = "0.0.0.0", port: int = 8000):
    """Chạy dashboard"""
    logger.info(f"Khởi động dashboard tại http://{host}:{port}")
    
    try:
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level="info",
            reload=False
        )
    except Exception as e:
        logger.error(f"Lỗi khi chạy dashboard: {e}")
        raise

def main():
    """Hàm main"""
    parser = argparse.ArgumentParser(description="Hệ thống Dự đoán Nguy cơ Cháy rừng")
    parser.add_argument("--mode", choices=["train", "dashboard", "full"], 
                       default="full", help="Chế độ chạy")
    parser.add_argument("--data-path", default="data/", 
                       help="Đường dẫn đến dữ liệu MODIS")
    parser.add_argument("--host", default="0.0.0.0", 
                       help="Host cho dashboard")
    parser.add_argument("--port", type=int, default=8000, 
                       help="Port cho dashboard")
    parser.add_argument("--create-sample", action="store_true",
                       help="Tạo dữ liệu mẫu")
    
    args = parser.parse_args()
    
    logger.info("=== KHỞI ĐỘNG HỆ THỐNG DỰ ĐOÁN NGUY CƠ CHÁY RỪNG ===")
    logger.info(f"Thời gian: {datetime.now()}")
    logger.info(f"Chế độ: {args.mode}")
    
    # 1. Tạo thư mục
    setup_directories()
    
    # 2. Kiểm tra dữ liệu
    if args.create_sample or not check_data_availability(args.data_path):
        create_sample_data()
    
    # 3. Huấn luyện mô hình (nếu cần)
    if args.mode in ["train", "full"]:
        if not train_model_if_needed():
            logger.error("Không thể huấn luyện mô hình")
            return
    
    # 4. Chạy dashboard
    if args.mode in ["dashboard", "full"]:
        run_dashboard(args.host, args.port)
    
    logger.info("=== HOÀN THÀNH ===")

if __name__ == "__main__":
    main()
