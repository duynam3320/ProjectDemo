"""
Module tích hợp dữ liệu môi trường (thời tiết, địa hình) cho dự đoán nguy cơ cháy rừng
"""

import requests
import pandas as pd
import numpy as np
import time
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnvironmentalDataFetcher:
    """Class lấy dữ liệu môi trường từ các API"""
    
    def __init__(self):
        """Khởi tạo với các API keys"""
        # OpenWeatherMap API (miễn phí với giới hạn)
        self.weather_api_key = os.getenv("OPENWEATHER_API_KEY", "")
        self.weather_base_url = "https://api.openweathermap.org/data/2.5"
        
        # Open-Meteo API (hoàn toàn miễn phí, không cần API key)
        self.meteo_base_url = "https://api.open-meteo.com/v1"
        
        # OpenTopography API cho độ cao (miễn phí)
        self.elevation_base_url = "https://api.opentopography.org/api/v1"
        self.elevation_api_key = os.getenv("OPENTOPOGRAPHY_API_KEY", "demo")
        
        # Rate limiting
        self.request_delay = 0.1  # 100ms giữa các request
        self.last_request_time = 0
        
    def _rate_limit(self):
        """Đảm bảo không vượt quá rate limit"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.request_delay:
            time.sleep(self.request_delay - time_since_last)
        self.last_request_time = time.time()
    
    def get_weather_data_openmeteo(self, lat: float, lon: float, 
                                 date: str = None) -> Dict:
        """
        Lấy dữ liệu thời tiết từ Open-Meteo API (miễn phí)
        
        Args:
            lat: Vĩ độ
            lon: Kinh độ
            date: Ngày (YYYY-MM-DD), mặc định là hôm nay
            
        Returns:
            Dictionary chứa dữ liệu thời tiết
        """
        try:
            self._rate_limit()
            
            # Nếu không có date, sử dụng hôm nay
            if date is None:
                date = datetime.now().strftime('%Y-%m-%d')
            
            # Chuyển đổi date thành timestamp
            if isinstance(date, str):
                target_date = datetime.strptime(date, '%Y-%m-%d')
            else:
                # Nếu date là Timestamp hoặc datetime object
                target_date = pd.to_datetime(date).to_pydatetime()
            start_date = target_date.strftime('%Y-%m-%d')
            end_date = (target_date + timedelta(days=1)).strftime('%Y-%m-%d')
            
            # Parameters cho Open-Meteo
            params = {
                'latitude': lat,
                'longitude': lon,
                'start_date': start_date,
                'end_date': end_date,
                'hourly': [
                    'temperature_2m',
                    'relative_humidity_2m',
                    'wind_speed_10m',
                    'wind_direction_10m',
                    'precipitation',
                    'surface_pressure',
                    'cloud_cover',
                    'visibility'
                ],
                'daily': [
                    'temperature_2m_max',
                    'temperature_2m_min',
                    'precipitation_sum',
                    'wind_speed_10m_max',
                    'wind_direction_10m_dominant'
                ]
            }
            
            response = requests.get(f"{self.meteo_base_url}/forecast", params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            # Xử lý dữ liệu
            if 'hourly' in data and 'daily' in data:
                # Lấy dữ liệu trung bình trong ngày
                hourly_data = data['hourly']
                daily_data = data['daily']
                
                # Tính toán các giá trị trung bình
                weather_data = {
                    'temperature_avg': np.mean(hourly_data['temperature_2m']),
                    'temperature_max': daily_data['temperature_2m_max'][0],
                    'temperature_min': daily_data['temperature_2m_min'][0],
                    'humidity_avg': np.mean(hourly_data['relative_humidity_2m']),
                    'wind_speed_avg': np.mean(hourly_data['wind_speed_10m']),
                    'wind_speed_max': daily_data['wind_speed_10m_max'][0],
                    'wind_direction': daily_data['wind_direction_10m_dominant'][0],
                    'precipitation': daily_data['precipitation_sum'][0],
                    'pressure_avg': np.mean(hourly_data['surface_pressure']),
                    'cloud_cover_avg': np.mean(hourly_data['cloud_cover']),
                    'visibility_avg': np.mean(hourly_data['visibility']),
                    'date': date,
                    'source': 'openmeteo'
                }
                
                logger.info(f"Đã lấy dữ liệu thời tiết cho {lat}, {lon} ngày {date}")
                return weather_data
            else:
                logger.warning(f"Không có dữ liệu thời tiết cho {lat}, {lon}")
                return self._get_default_weather_data()
                
        except Exception as e:
            logger.error(f"Lỗi khi lấy dữ liệu thời tiết: {e}")
            return self._get_default_weather_data()
    
    def get_weather_data_openweather(self, lat: float, lon: float, 
                                   date: str = None) -> Dict:
        """
        Lấy dữ liệu thời tiết từ OpenWeatherMap API
        
        Args:
            lat: Vĩ độ
            lon: Kinh độ
            date: Ngày (YYYY-MM-DD)
            
        Returns:
            Dictionary chứa dữ liệu thời tiết
        """
        if not self.weather_api_key:
            logger.warning("Không có OpenWeatherMap API key, sử dụng Open-Meteo")
            return self.get_weather_data_openmeteo(lat, lon, date)
        
        try:
            self._rate_limit()
            
            # OpenWeatherMap One Call API
            params = {
                'lat': lat,
                'lon': lon,
                'appid': self.weather_api_key,
                'units': 'metric',
                'exclude': 'minutely,alerts'
            }
            
            response = requests.get(f"{self.weather_base_url}/onecall", params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            # Xử lý dữ liệu hiện tại
            current = data.get('current', {})
            weather_data = {
                'temperature_avg': current.get('temp', 0),
                'temperature_max': current.get('temp', 0),
                'temperature_min': current.get('temp', 0),
                'humidity_avg': current.get('humidity', 0),
                'wind_speed_avg': current.get('wind_speed', 0),
                'wind_speed_max': current.get('wind_speed', 0),
                'wind_direction': current.get('wind_deg', 0),
                'precipitation': current.get('rain', {}).get('1h', 0) if 'rain' in current else 0,
                'pressure_avg': current.get('pressure', 0),
                'cloud_cover_avg': current.get('clouds', 0),
                'visibility_avg': current.get('visibility', 0) / 1000,  # Convert to km
                'date': date or datetime.now().strftime('%Y-%m-%d'),
                'source': 'openweather'
            }
            
            logger.info(f"Đã lấy dữ liệu thời tiết từ OpenWeatherMap cho {lat}, {lon}")
            return weather_data
            
        except Exception as e:
            logger.error(f"Lỗi khi lấy dữ liệu từ OpenWeatherMap: {e}")
            return self.get_weather_data_openmeteo(lat, lon, date)
    
    def get_elevation_data(self, lat: float, lon: float) -> Dict:
        """
        Lấy dữ liệu độ cao từ OpenTopography API
        
        Args:
            lat: Vĩ độ
            lon: Kinh độ
            
        Returns:
            Dictionary chứa dữ liệu độ cao
        """
        try:
            self._rate_limit()
            
            # Sử dụng OpenTopography Global Raster API
            params = {
                'demtype': 'SRTMGL3',  # SRTM Global 3 arc-second
                'south': lat - 0.01,
                'north': lat + 0.01,
                'west': lon - 0.01,
                'east': lon + 0.01,
                'outputFormat': 'GTiff',
                'API_Key': self.elevation_api_key
            }
            
            # Thay vì download file, sử dụng API khác đơn giản hơn
            # Sử dụng Open-Elevation API (miễn phí)
            elevation_url = "https://api.open-elevation.com/api/v1/lookup"
            payload = {
                "locations": [{"latitude": lat, "longitude": lon}]
            }
            
            response = requests.post(elevation_url, json=payload, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if 'results' in data and len(data['results']) > 0:
                elevation = data['results'][0]['elevation']
                
                elevation_data = {
                    'elevation': elevation,
                    'latitude': lat,
                    'longitude': lon,
                    'source': 'open-elevation'
                }
                
                logger.info(f"Đã lấy dữ liệu độ cao: {elevation}m cho {lat}, {lon}")
                return elevation_data
            else:
                logger.warning(f"Không có dữ liệu độ cao cho {lat}, {lon}")
                return self._get_default_elevation_data(lat, lon)
                
        except Exception as e:
            logger.error(f"Lỗi khi lấy dữ liệu độ cao: {e}")
            return self._get_default_elevation_data(lat, lon)
    
    def get_land_cover_data(self, lat: float, lon: float) -> Dict:
        """
        Lấy dữ liệu loại đất/vegetation từ OpenLandMap API
        
        Args:
            lat: Vĩ độ
            lon: Kinh độ
            
        Returns:
            Dictionary chứa dữ liệu loại đất
        """
        try:
            self._rate_limit()
            
            # Sử dụng OpenLandMap API (miễn phí)
            # Land cover classification
            url = f"https://api.openlandmap.org/v1/landcover/landcover-2015"
            params = {
                'lat': lat,
                'lon': lon,
                'format': 'json'
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if 'data' in data:
                land_cover = data['data'].get('landcover', 0)
                
                # Chuyển đổi land cover code thành tên
                land_cover_names = {
                    0: 'Unknown',
                    10: 'Cropland',
                    20: 'Grassland',
                    30: 'Shrubland',
                    40: 'Forest',
                    50: 'Wetland',
                    60: 'Water',
                    70: 'Urban',
                    80: 'Barren',
                    90: 'Snow/Ice'
                }
                
                land_cover_data = {
                    'land_cover_code': land_cover,
                    'land_cover_name': land_cover_names.get(land_cover, 'Unknown'),
                    'latitude': lat,
                    'longitude': lon,
                    'source': 'openlandmap'
                }
                
                logger.info(f"Đã lấy dữ liệu loại đất: {land_cover_data['land_cover_name']} cho {lat}, {lon}")
                return land_cover_data
            else:
                return self._get_default_land_cover_data(lat, lon)
                
        except Exception as e:
            logger.error(f"Lỗi khi lấy dữ liệu loại đất: {e}")
            return self._get_default_land_cover_data(lat, lon)
    
    def get_comprehensive_environmental_data(self, lat: float, lon: float, 
                                           date: str = None) -> Dict:
        """
        Lấy tất cả dữ liệu môi trường cho một vị trí
        
        Args:
            lat: Vĩ độ
            lon: Kinh độ
            date: Ngày (YYYY-MM-DD)
            
        Returns:
            Dictionary chứa tất cả dữ liệu môi trường
        """
        logger.info(f"Lấy dữ liệu môi trường cho {lat}, {lon} ngày {date}")
        
        # Lấy dữ liệu song song để tăng tốc
        with ThreadPoolExecutor(max_workers=3) as executor:
            # Submit các task
            weather_future = executor.submit(self.get_weather_data_openmeteo, lat, lon, date)
            elevation_future = executor.submit(self.get_elevation_data, lat, lon)
            land_cover_future = executor.submit(self.get_land_cover_data, lat, lon)
            
            # Lấy kết quả
            weather_data = weather_future.result()
            elevation_data = elevation_future.result()
            land_cover_data = land_cover_future.result()
        
        # Kết hợp tất cả dữ liệu
        comprehensive_data = {
            **weather_data,
            **elevation_data,
            **land_cover_data,
            'latitude': lat,
            'longitude': lon,
            'timestamp': datetime.now().isoformat()
        }
        
        return comprehensive_data
    
    def enhance_modis_data(self, modis_df: pd.DataFrame, 
                          max_workers: int = 5) -> pd.DataFrame:
        """
        Tăng cường dữ liệu MODIS với thông tin môi trường
        
        Args:
            modis_df: DataFrame chứa dữ liệu MODIS
            max_workers: Số luồng song song
            
        Returns:
            DataFrame đã được tăng cường
        """
        logger.info(f"Bắt đầu tăng cường {len(modis_df)} điểm cháy với dữ liệu môi trường")
        
        enhanced_data = []
        
        # Xử lý theo batch để tránh quá tải API
        batch_size = 50
        total_batches = (len(modis_df) + batch_size - 1) // batch_size
        
        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(modis_df))
            batch_df = modis_df.iloc[start_idx:end_idx]
            
            logger.info(f"Xử lý batch {batch_idx + 1}/{total_batches} ({len(batch_df)} điểm)")
            
            # Xử lý song song trong batch
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = []
                
                for _, row in batch_df.iterrows():
                    lat = row.geometry.y
                    lon = row.geometry.x
                    date = row.get('date', datetime.now().strftime('%Y-%m-%d'))
                    
                    future = executor.submit(
                        self.get_comprehensive_environmental_data, 
                        lat, lon, date
                    )
                    futures.append((future, row))
                
                # Thu thập kết quả
                for future, original_row in futures:
                    try:
                        env_data = future.result()
                        
                        # Kết hợp dữ liệu gốc với dữ liệu môi trường
                        enhanced_row = {**original_row.to_dict(), **env_data}
                        enhanced_data.append(enhanced_row)
                        
                    except Exception as e:
                        logger.error(f"Lỗi khi xử lý điểm {original_row.name}: {e}")
                        # Thêm dữ liệu mặc định
                        enhanced_row = {**original_row.to_dict(), **self._get_default_environmental_data()}
                        enhanced_data.append(enhanced_row)
            
            # Nghỉ giữa các batch để tránh rate limit
            if batch_idx < total_batches - 1:
                time.sleep(1)
        
        enhanced_df = pd.DataFrame(enhanced_data)
        logger.info(f"Hoàn thành tăng cường dữ liệu: {len(enhanced_df)} điểm")
        
        return enhanced_df
    
    def _get_default_weather_data(self) -> Dict:
        """Dữ liệu thời tiết mặc định khi không lấy được"""
        return {
            'temperature_avg': 25.0,
            'temperature_max': 30.0,
            'temperature_min': 20.0,
            'humidity_avg': 60.0,
            'wind_speed_avg': 5.0,
            'wind_speed_max': 10.0,
            'wind_direction': 180.0,
            'precipitation': 0.0,
            'pressure_avg': 1013.25,
            'cloud_cover_avg': 50.0,
            'visibility_avg': 10.0,
            'source': 'default'
        }
    
    def _get_default_elevation_data(self, lat: float, lon: float) -> Dict:
        """Dữ liệu độ cao mặc định"""
        return {
            'elevation': 100.0,  # Mặc định 100m
            'latitude': lat,
            'longitude': lon,
            'source': 'default'
        }
    
    def _get_default_land_cover_data(self, lat: float, lon: float) -> Dict:
        """Dữ liệu loại đất mặc định"""
        return {
            'land_cover_code': 40,  # Forest
            'land_cover_name': 'Forest',
            'latitude': lat,
            'longitude': lon,
            'source': 'default'
        }
    
    def _get_default_environmental_data(self) -> Dict:
        """Dữ liệu môi trường mặc định"""
        return {
            **self._get_default_weather_data(),
            'elevation': 100.0,
            'land_cover_code': 40,
            'land_cover_name': 'Forest',
            'source': 'default'
        }

class EnvironmentalFeatureEngineer:
    """Class tạo features từ dữ liệu môi trường"""
    
    @staticmethod
    def create_fire_risk_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Tạo các features liên quan đến nguy cơ cháy rừng
        
        Args:
            df: DataFrame chứa dữ liệu MODIS + môi trường
            
        Returns:
            DataFrame với các features mới
        """
        df = df.copy()
        
        # 1. Fire Weather Index (FWI) - chỉ số thời tiết cháy rừng
        df['fwi'] = EnvironmentalFeatureEngineer._calculate_fwi(
            df['temperature_avg'], 
            df['humidity_avg'], 
            df['wind_speed_avg'], 
            df['precipitation']
        )
        
        # 2. Drought Index - chỉ số hạn hán
        df['drought_index'] = EnvironmentalFeatureEngineer._calculate_drought_index(
            df['temperature_avg'], 
            df['humidity_avg'], 
            df['precipitation']
        )
        
        # 3. Vegetation Stress Index - chỉ số stress thực vật
        df['vegetation_stress'] = EnvironmentalFeatureEngineer._calculate_vegetation_stress(
            df['temperature_avg'], 
            df['humidity_avg'], 
            df['land_cover_code']
        )
        
        # 4. Topographic Fire Risk - nguy cơ cháy theo địa hình
        df['topographic_risk'] = EnvironmentalFeatureEngineer._calculate_topographic_risk(
            df['elevation'], 
            df['wind_direction']
        )
        
        # 5. Land Cover Fire Susceptibility - khả năng cháy theo loại đất
        df['land_cover_susceptibility'] = EnvironmentalFeatureEngineer._calculate_land_cover_susceptibility(
            df['land_cover_code']
        )
        
        # 6. Combined Fire Risk Score - điểm nguy cơ tổng hợp
        df['combined_fire_risk'] = (
            df['fwi'] * 0.3 +
            df['drought_index'] * 0.25 +
            df['vegetation_stress'] * 0.2 +
            df['topographic_risk'] * 0.15 +
            df['land_cover_susceptibility'] * 0.1
        )
        
        return df
    
    @staticmethod
    def _calculate_fwi(temperature, humidity, wind_speed, precipitation):
        """Tính Fire Weather Index"""
        # Simplified FWI calculation
        # Nhiệt độ cao, độ ẩm thấp, gió mạnh, không mưa = nguy cơ cao
        temp_factor = np.clip((temperature - 20) / 20, 0, 1)  # Normalize 20-40°C
        humidity_factor = np.clip((100 - humidity) / 100, 0, 1)  # Lower humidity = higher risk
        wind_factor = np.clip(wind_speed / 20, 0, 1)  # Normalize wind speed
        rain_factor = np.clip(1 - precipitation / 10, 0, 1)  # No rain = higher risk
        
        fwi = (temp_factor + humidity_factor + wind_factor + rain_factor) / 4
        return fwi
    
    @staticmethod
    def _calculate_drought_index(temperature, humidity, precipitation):
        """Tính chỉ số hạn hán"""
        # Nhiệt độ cao, độ ẩm thấp, ít mưa = hạn hán
        temp_factor = np.clip((temperature - 25) / 15, 0, 1)
        humidity_factor = np.clip((50 - humidity) / 50, 0, 1)
        rain_factor = np.clip(1 - precipitation / 5, 0, 1)
        
        drought_index = (temp_factor + humidity_factor + rain_factor) / 3
        return drought_index
    
    @staticmethod
    def _calculate_vegetation_stress(temperature, humidity, land_cover):
        """Tính chỉ số stress thực vật"""
        # Nhiệt độ cao, độ ẩm thấp = stress cao
        temp_stress = np.clip((temperature - 30) / 10, 0, 1)
        humidity_stress = np.clip((40 - humidity) / 40, 0, 1)
        
        # Một số loại đất dễ bị stress hơn
        land_cover_stress = np.where(
            land_cover == 40, 0.8,  # Forest - high stress
            np.where(land_cover == 30, 0.6,  # Shrubland - medium stress
            np.where(land_cover == 20, 0.4,  # Grassland - low stress
            0.2))  # Other - very low stress
        )
        
        vegetation_stress = (temp_stress + humidity_stress + land_cover_stress) / 3
        return vegetation_stress
    
    @staticmethod
    def _calculate_topographic_risk(elevation, wind_direction):
        """Tính nguy cơ cháy theo địa hình"""
        # Độ cao cao hơn = nguy cơ cao hơn (gió mạnh hơn, khô hơn)
        elevation_risk = np.clip(elevation / 2000, 0, 1)
        
        # Hướng gió ảnh hưởng đến lan truyền cháy
        wind_risk = np.clip(np.abs(wind_direction - 180) / 180, 0, 1)
        
        topographic_risk = (elevation_risk + wind_risk) / 2
        return topographic_risk
    
    @staticmethod
    def _calculate_land_cover_susceptibility(land_cover):
        """Tính khả năng cháy theo loại đất"""
        # Forest = 1.0, Shrubland = 0.8, Grassland = 0.6, etc.
        susceptibility_map = {
            40: 1.0,  # Forest
            30: 0.8,  # Shrubland
            20: 0.6,  # Grassland
            10: 0.3,  # Cropland
            70: 0.1,  # Urban
            60: 0.0,  # Water
            80: 0.2,  # Barren
            50: 0.4,  # Wetland
            90: 0.0   # Snow/Ice
        }
        
        susceptibility = np.array([susceptibility_map.get(code, 0.5) for code in land_cover])
        return susceptibility

if __name__ == "__main__":
    # Test script
    fetcher = EnvironmentalDataFetcher()
    
    # Test với một điểm
    test_lat, test_lon = 10.8231, 106.6297
    test_date = "2024-01-15"
    
    print("Testing environmental data fetching...")
    env_data = fetcher.get_comprehensive_environmental_data(test_lat, test_lon, test_date)
    print(f"Environmental data: {env_data}")
    
    # Test feature engineering
    test_df = pd.DataFrame([env_data])
    engineer = EnvironmentalFeatureEngineer()
    enhanced_df = engineer.create_fire_risk_features(test_df)
    print(f"Enhanced features: {enhanced_df.columns.tolist()}")
