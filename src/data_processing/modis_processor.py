"""
Module xử lý dữ liệu MODIS cho dự đoán nguy cơ cháy rừng
"""

import pandas as pd
import geopandas as gpd
import numpy as np
from datetime import datetime, timedelta
import rasterio
from rasterio.mask import mask
import os
from typing import List, Tuple, Optional
import logging

# Import environmental data module
from .environmental_data import EnvironmentalDataFetcher, EnvironmentalFeatureEngineer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MODISProcessor:
    """Class xử lý dữ liệu MODIS hotspots"""
    
    def __init__(self, data_path: str, enhance_with_environmental: bool = True):
        """
        Khởi tạo MODISProcessor
        
        Args:
            data_path: Đường dẫn đến thư mục chứa dữ liệu MODIS
            enhance_with_environmental: Có tăng cường với dữ liệu môi trường không
        """
        self.data_path = data_path
        self.fire_data = None
        self.processed_data = None
        self.enhanced_data = None
        self.enhance_with_environmental = enhance_with_environmental
        
        # Khởi tạo environmental data fetcher
        if self.enhance_with_environmental:
            self.env_fetcher = EnvironmentalDataFetcher()
            self.feature_engineer = EnvironmentalFeatureEngineer()
        
    def load_modis_data(self, file_pattern: str = "*.shp") -> gpd.GeoDataFrame:
        """
        Load dữ liệu MODIS từ shapefile
        
        Args:
            file_pattern: Pattern để tìm file shapefile
            
        Returns:
            GeoDataFrame chứa dữ liệu MODIS
        """
        try:
            # Tìm file shapefile
            shapefile_path = None
            for file in os.listdir(self.data_path):
                if file.endswith('.shp'):
                    shapefile_path = os.path.join(self.data_path, file)
                    break
            
            if not shapefile_path:
                raise FileNotFoundError("Không tìm thấy file shapefile MODIS")
            
            # Load dữ liệu
            self.fire_data = gpd.read_file(shapefile_path)
            logger.info(f"Đã load {len(self.fire_data)} điểm cháy từ {shapefile_path}")
            
            return self.fire_data
            
        except Exception as e:
            logger.error(f"Lỗi khi load dữ liệu MODIS: {e}")
            raise
    
    def preprocess_fire_data(self) -> gpd.GeoDataFrame:
        """
        Tiền xử lý dữ liệu cháy rừng
        
        Returns:
            GeoDataFrame đã được tiền xử lý
        """
        if self.fire_data is None:
            raise ValueError("Chưa load dữ liệu MODIS. Gọi load_modis_data() trước.")
        
        # Tạo bản sao để xử lý
        processed = self.fire_data.copy()
        
        # Chuyển đổi cột ngày tháng
        if 'ACQ_DATE' in processed.columns:
            processed['date'] = pd.to_datetime(processed['ACQ_DATE'])
        elif 'DATE' in processed.columns:
            processed['date'] = pd.to_datetime(processed['DATE'])
        
        # Chuyển đổi cột thời gian
        if 'ACQ_TIME' in processed.columns:
            processed['time'] = pd.to_datetime(processed['ACQ_TIME'], format='%H%M').dt.time
        
        # Tạo timestamp đầy đủ
        if 'date' in processed.columns and 'time' in processed.columns:
            processed['datetime'] = pd.to_datetime(
                processed['date'].astype(str) + ' ' + processed['time'].astype(str)
            )
        
        # Làm sạch dữ liệu
        processed = processed.dropna(subset=['geometry'])
        
        # Thêm các features cơ bản
        processed['year'] = processed['datetime'].dt.year
        processed['month'] = processed['datetime'].dt.month
        processed['day_of_year'] = processed['datetime'].dt.dayofyear
        processed['hour'] = processed['datetime'].dt.hour
        
        # Confidence level (nếu có)
        if 'CONFIDENCE' in processed.columns:
            processed['confidence_level'] = processed['CONFIDENCE']
        else:
            processed['confidence_level'] = 1  # Default confidence
        
        # Fire Radiative Power (nếu có)
        if 'FRP' in processed.columns:
            processed['fire_radiative_power'] = processed['FRP']
        else:
            processed['fire_radiative_power'] = 0
        
        self.processed_data = processed
        logger.info(f"Đã tiền xử lý {len(processed)} điểm cháy")
        
        return processed
    
    def create_grid_features(self, grid_size: float = 0.1) -> pd.DataFrame:
        """
        Tạo features theo lưới địa lý
        
        Args:
            grid_size: Kích thước lưới (độ)
            
        Returns:
            DataFrame với features theo lưới
        """
        if self.processed_data is None:
            raise ValueError("Chưa tiền xử lý dữ liệu. Gọi preprocess_fire_data() trước.")
        
        # Tạo lưới
        bounds = self.processed_data.total_bounds
        x_min, y_min, x_max, y_max = bounds
        
        # Tạo grid cells
        x_coords = np.arange(x_min, x_max + grid_size, grid_size)
        y_coords = np.arange(y_min, y_max + grid_size, grid_size)
        
        grid_features = []
        
        for i, x in enumerate(x_coords[:-1]):
            for j, y in enumerate(y_coords[:-1]):
                # Tạo bounding box cho cell
                cell_bounds = (x, y, x + grid_size, y + grid_size)
                
                # Đếm số điểm cháy trong cell
                fires_in_cell = self.processed_data.cx[
                    cell_bounds[0]:cell_bounds[2],
                    cell_bounds[1]:cell_bounds[3]
                ]
                
                if len(fires_in_cell) > 0:
                    grid_features.append({
                        'grid_id': f"{i}_{j}",
                        'lon_min': x,
                        'lon_max': x + grid_size,
                        'lat_min': y,
                        'lat_max': y + grid_size,
                        'lon_center': x + grid_size/2,
                        'lat_center': y + grid_size/2,
                        'fire_count': len(fires_in_cell),
                        'avg_confidence': pd.to_numeric(fires_in_cell['confidence_level'], errors='coerce').mean(),
                        'avg_frp': pd.to_numeric(fires_in_cell['fire_radiative_power'], errors='coerce').mean(),
                        'max_frp': fires_in_cell['fire_radiative_power'].max(),
                        'first_fire_date': fires_in_cell['datetime'].min(),
                        'last_fire_date': fires_in_cell['datetime'].max()
                    })
        
        grid_df = pd.DataFrame(grid_features)
        logger.info(f"Đã tạo {len(grid_df)} grid cells")
        
        return grid_df
    
    def create_temporal_features(self, time_window: int = 7) -> pd.DataFrame:
        """
        Tạo features thời gian cho mô hình LSTM
        
        Args:
            time_window: Cửa sổ thời gian (ngày)
            
        Returns:
            DataFrame với features thời gian
        """
        if self.processed_data is None:
            raise ValueError("Chưa tiền xử lý dữ liệu. Gọi preprocess_fire_data() trước.")
        
        # Nhóm theo ngày
        # Đảm bảo các cột numeric trước khi groupby
        self.processed_data['confidence_level'] = pd.to_numeric(self.processed_data['confidence_level'], errors='coerce')
        self.processed_data['fire_radiative_power'] = pd.to_numeric(self.processed_data['fire_radiative_power'], errors='coerce')
        
        daily_fires = self.processed_data.groupby('date').agg({
            'geometry': 'count',
            'confidence_level': 'mean',
            'fire_radiative_power': ['mean', 'max', 'sum']
        }).reset_index()
        
        # Flatten column names
        daily_fires.columns = ['date', 'fire_count', 'avg_confidence', 
                              'avg_frp', 'max_frp', 'total_frp']
        
        # Tạo time series
        date_range = pd.date_range(
            start=daily_fires['date'].min(),
            end=daily_fires['date'].max(),
            freq='D'
        )
        
        time_series = pd.DataFrame({'date': date_range})
        time_series = time_series.merge(daily_fires, on='date', how='left')
        time_series = time_series.fillna(0)
        
        # Tạo lag features
        for lag in range(1, time_window + 1):
            time_series[f'fire_count_lag_{lag}'] = time_series['fire_count'].shift(lag)
            time_series[f'avg_frp_lag_{lag}'] = time_series['avg_frp'].shift(lag)
        
        # Tạo rolling statistics
        for window in [3, 7, 14]:
            time_series[f'fire_count_rolling_{window}'] = pd.to_numeric(time_series['fire_count'], errors='coerce').rolling(window).mean()
            time_series[f'fire_count_rolling_std_{window}'] = pd.to_numeric(time_series['fire_count'], errors='coerce').rolling(window).std()
        
        # Thêm features thời gian
        time_series['year'] = time_series['date'].dt.year
        time_series['month'] = time_series['date'].dt.month
        time_series['day_of_year'] = time_series['date'].dt.dayofyear
        time_series['day_of_week'] = time_series['date'].dt.dayofweek
        time_series['is_weekend'] = time_series['day_of_week'].isin([5, 6]).astype(int)
        
        # Loại bỏ NaN
        time_series = time_series.dropna()
        
        logger.info(f"Đã tạo time series với {len(time_series)} ngày")
        
        return time_series
    
    def save_processed_data(self, output_path: str):
        """
        Lưu dữ liệu đã xử lý
        
        Args:
            output_path: Đường dẫn lưu file
        """
        if self.processed_data is None:
            raise ValueError("Chưa có dữ liệu đã xử lý")
        
        # Lưu dữ liệu gốc
        self.processed_data.to_file(f"{output_path}_processed.shp")
        
        # Lưu grid features
        grid_features = self.create_grid_features()
        grid_features.to_csv(f"{output_path}_grid_features.csv", index=False)
        
        # Lưu temporal features
        temporal_features = self.create_temporal_features()
        temporal_features.to_csv(f"{output_path}_temporal_features.csv", index=False)
        
        logger.info(f"Đã lưu dữ liệu đã xử lý tại {output_path}")
    
    def enhance_with_environmental_data(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        """
        Tăng cường dữ liệu MODIS với thông tin môi trường
        
        Args:
            sample_size: Số lượng điểm để xử lý (None = tất cả)
            
        Returns:
            DataFrame đã được tăng cường
        """
        if not self.enhance_with_environmental:
            logger.warning("Environmental enhancement is disabled")
            return self.processed_data
        
        if self.processed_data is None:
            raise ValueError("Chưa có dữ liệu đã xử lý. Gọi preprocess_fire_data() trước.")
        
        # Lấy sample nếu cần
        data_to_enhance = self.processed_data
        if sample_size and len(data_to_enhance) > sample_size:
            data_to_enhance = data_to_enhance.sample(n=sample_size, random_state=42)
            logger.info(f"Chỉ xử lý {sample_size} điểm đầu tiên")
        
        logger.info(f"Bắt đầu tăng cường {len(data_to_enhance)} điểm với dữ liệu môi trường...")
        
        # Tăng cường dữ liệu
        self.enhanced_data = self.env_fetcher.enhance_modis_data(data_to_enhance)
        
        # Tạo features từ dữ liệu môi trường
        self.enhanced_data = self.feature_engineer.create_fire_risk_features(self.enhanced_data)
        
        logger.info(f"Hoàn thành tăng cường dữ liệu với {len(self.enhanced_data.columns)} cột")
        
        return self.enhanced_data
    
    def get_enhanced_features(self) -> List[str]:
        """
        Lấy danh sách các features đã tăng cường
        
        Returns:
            List tên các features
        """
        if self.enhanced_data is None:
            return []
        
        # Các features môi trường mới
        environmental_features = [
            'temperature_avg', 'temperature_max', 'temperature_min',
            'humidity_avg', 'wind_speed_avg', 'wind_speed_max', 'wind_direction',
            'precipitation', 'pressure_avg', 'cloud_cover_avg', 'visibility_avg',
            'elevation', 'land_cover_code', 'land_cover_name',
            'fwi', 'drought_index', 'vegetation_stress', 'topographic_risk',
            'land_cover_susceptibility', 'combined_fire_risk'
        ]
        
        # Lọc features có trong data
        available_features = [col for col in environmental_features if col in self.enhanced_data.columns]
        
        return available_features
    
    def save_enhanced_data(self, output_path: str):
        """
        Lưu dữ liệu đã tăng cường
        
        Args:
            output_path: Đường dẫn lưu file
        """
        if self.enhanced_data is None:
            raise ValueError("Chưa có dữ liệu đã tăng cường")
        
        # Lưu dữ liệu đã tăng cường
        self.enhanced_data.to_csv(f"{output_path}_enhanced.csv", index=False)
        
        # Lưu summary
        summary = {
            'total_points': len(self.enhanced_data),
            'features': list(self.enhanced_data.columns),
            'environmental_features': self.get_enhanced_features(),
            'date_range': {
                'start': self.enhanced_data['date'].min(),
                'end': self.enhanced_data['date'].max()
            },
            'geographic_bounds': {
                'lat_min': self.enhanced_data['geometry'].apply(lambda x: x.y).min(),
                'lat_max': self.enhanced_data['geometry'].apply(lambda x: x.y).max(),
                'lon_min': self.enhanced_data['geometry'].apply(lambda x: x.x).min(),
                'lon_max': self.enhanced_data['geometry'].apply(lambda x: x.x).max()
            }
        }
        
        import json
        with open(f"{output_path}_summary.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        logger.info(f"Đã lưu dữ liệu đã tăng cường tại {output_path}")

if __name__ == "__main__":
    # Test script
    processor = MODISProcessor("data/", enhance_with_environmental=True)
    fire_data = processor.load_modis_data()
    processed_data = processor.preprocess_fire_data()
    
    # Tăng cường với dữ liệu môi trường (sample nhỏ để test)
    enhanced_data = processor.enhance_with_environmental_data(sample_size=10)
    
    # Lưu dữ liệu
    processor.save_processed_data("data/processed_modis")
    processor.save_enhanced_data("data/enhanced_modis")
