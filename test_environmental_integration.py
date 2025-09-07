"""
Script test tích hợp dữ liệu môi trường với MODIS
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime

# Thêm path để import modules
sys.path.append('src')

from data_processing.modis_processor import MODISProcessor
from data_processing.environmental_data import EnvironmentalDataFetcher, EnvironmentalFeatureEngineer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_environmental_apis():
    """Test các API lấy dữ liệu môi trường"""
    logger.info("=== TEST ENVIRONMENTAL APIs ===")
    
    fetcher = EnvironmentalDataFetcher()
    
    # Test với một điểm ở Việt Nam
    test_lat, test_lon = 10.8231, 106.6297  # TP.HCM
    test_date = "2024-01-15"
    
    try:
        # Test weather data
        logger.info("Testing weather data...")
        weather_data = fetcher.get_weather_data_openmeteo(test_lat, test_lon, test_date)
        logger.info(f"Weather data: {weather_data}")
        
        # Test elevation data
        logger.info("Testing elevation data...")
        elevation_data = fetcher.get_elevation_data(test_lat, test_lon)
        logger.info(f"Elevation data: {elevation_data}")
        
        # Test land cover data
        logger.info("Testing land cover data...")
        land_cover_data = fetcher.get_land_cover_data(test_lat, test_lon)
        logger.info(f"Land cover data: {land_cover_data}")
        
        # Test comprehensive data
        logger.info("Testing comprehensive environmental data...")
        comprehensive_data = fetcher.get_comprehensive_environmental_data(test_lat, test_lon, test_date)
        logger.info(f"Comprehensive data keys: {list(comprehensive_data.keys())}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error testing environmental APIs: {e}")
        return False

def test_feature_engineering():
    """Test tạo features từ dữ liệu môi trường"""
    logger.info("=== TEST FEATURE ENGINEERING ===")
    
    try:
        # Tạo dữ liệu mẫu
        sample_data = {
            'temperature_avg': [25.0, 30.0, 35.0],
            'humidity_avg': [60.0, 40.0, 20.0],
            'wind_speed_avg': [5.0, 10.0, 15.0],
            'precipitation': [0.0, 0.0, 0.0],
            'elevation': [100.0, 500.0, 1000.0],
            'wind_direction': [180.0, 270.0, 360.0],
            'land_cover_code': [40, 30, 20]  # Forest, Shrubland, Grassland
        }
        
        df = pd.DataFrame(sample_data)
        
        # Tạo features
        engineer = EnvironmentalFeatureEngineer()
        enhanced_df = engineer.create_fire_risk_features(df)
        
        logger.info(f"Original columns: {list(df.columns)}")
        logger.info(f"Enhanced columns: {list(enhanced_df.columns)}")
        logger.info(f"New features: {[col for col in enhanced_df.columns if col not in df.columns]}")
        
        # Hiển thị một số giá trị
        logger.info(f"FWI values: {enhanced_df['fwi'].tolist()}")
        logger.info(f"Drought index: {enhanced_df['drought_index'].tolist()}")
        logger.info(f"Combined fire risk: {enhanced_df['combined_fire_risk'].tolist()}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error testing feature engineering: {e}")
        return False

def test_modis_enhancement():
    """Test tăng cường dữ liệu MODIS với thông tin môi trường"""
    logger.info("=== TEST MODIS ENHANCEMENT ===")
    
    try:
        # Khởi tạo processor
        processor = MODISProcessor("data/", enhance_with_environmental=True)
        
        # Load dữ liệu MODIS
        fire_data = processor.load_modis_data()
        logger.info(f"Loaded {len(fire_data)} fire points")
        
        # Tiền xử lý dữ liệu
        processed_data = processor.preprocess_fire_data()
        logger.info(f"Processed {len(processed_data)} fire points")
        
        # Tăng cường với dữ liệu môi trường (chỉ 5 điểm để test nhanh)
        enhanced_data = processor.enhance_with_environmental_data(sample_size=5)
        logger.info(f"Enhanced {len(enhanced_data)} fire points")
        
        # Hiển thị thông tin
        logger.info(f"Enhanced data columns: {list(enhanced_data.columns)}")
        logger.info(f"Environmental features: {processor.get_enhanced_features()}")
        
        # Hiển thị một số dữ liệu
        if len(enhanced_data) > 0:
            sample_row = enhanced_data.iloc[0]
            logger.info(f"Sample enhanced data:")
            for col in ['temperature_avg', 'humidity_avg', 'elevation', 'fwi', 'combined_fire_risk']:
                if col in sample_row:
                    logger.info(f"  {col}: {sample_row[col]}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error testing MODIS enhancement: {e}")
        return False

def test_model_with_enhanced_features():
    """Test mô hình với features đã tăng cường"""
    logger.info("=== TEST MODEL WITH ENHANCED FEATURES ===")
    
    try:
        from models.lstm_fire_model import LSTMFirePredictor
        
        # Tạo dữ liệu mẫu với features môi trường
        np.random.seed(42)
        n_samples = 50
        
        # Features cơ bản
        basic_features = {
            'fire_count': np.random.poisson(2, n_samples),
            'avg_confidence': np.random.uniform(0.1, 1.0, n_samples),
            'avg_frp': np.random.exponential(10, n_samples),
            'max_frp': np.random.exponential(20, n_samples),
            'total_frp': np.random.exponential(50, n_samples),
            'fire_count_lag_1': np.random.poisson(1, n_samples),
            'fire_count_lag_7': np.random.poisson(1, n_samples),
            'avg_frp_lag_1': np.random.exponential(8, n_samples),
            'fire_count_rolling_7': np.random.poisson(2, n_samples),
            'fire_count_rolling_std_7': np.random.exponential(1, n_samples),
            'month': np.random.randint(1, 13, n_samples),
            'day_of_year': np.random.randint(1, 366, n_samples),
            'is_weekend': np.random.randint(0, 2, n_samples)
        }
        
        # Features môi trường
        environmental_features = {
            'temperature_avg': np.random.uniform(20, 35, n_samples),
            'humidity_avg': np.random.uniform(20, 80, n_samples),
            'wind_speed_avg': np.random.uniform(0, 20, n_samples),
            'precipitation': np.random.exponential(2, n_samples),
            'elevation': np.random.uniform(0, 2000, n_samples),
            'land_cover_code': np.random.choice([10, 20, 30, 40], n_samples),
            'fwi': np.random.uniform(0, 1, n_samples),
            'drought_index': np.random.uniform(0, 1, n_samples),
            'vegetation_stress': np.random.uniform(0, 1, n_samples),
            'topographic_risk': np.random.uniform(0, 1, n_samples),
            'land_cover_susceptibility': np.random.uniform(0, 1, n_samples),
            'combined_fire_risk': np.random.uniform(0, 1, n_samples)
        }
        
        # Kết hợp tất cả features
        all_features = {**basic_features, **environmental_features}
        df = pd.DataFrame(all_features)
        
        # Tạo target
        df['fire_risk'] = (df['fire_count'] > 2).astype(float)
        
        # Test model
        predictor = LSTMFirePredictor(sequence_length=10, n_features=len(all_features))
        model = predictor.build_model(lstm_units=[32, 16], dropout_rate=0.2)
        
        logger.info("✅ Đã xây dựng mô hình LSTM với features môi trường")
        
        # Test training với dữ liệu nhỏ
        X, y = predictor.prepare_data(df, target_column='fire_risk')
        
        if len(X) > 0:
            results = predictor.train(
                X, y,
                validation_split=0.2,
                epochs=3,  # Chỉ 3 epochs để test nhanh
                batch_size=16,
                model_path="models/test_enhanced_model.h5"
            )
            
            logger.info(f"✅ Hoàn thành training với features môi trường. Validation R²: {results['metrics']['val_r2']:.4f}")
            
            # Test prediction
            test_pred = predictor.predict(X[:3])
            logger.info(f"✅ Test prediction: {test_pred.flatten()}")
            
            return True
        else:
            logger.warning("Không đủ dữ liệu để training")
            return False
        
    except Exception as e:
        logger.error(f"Error testing model with enhanced features: {e}")
        return False

def main():
    """Main test function"""
    logger.info("🔥 BẮT ĐẦU TEST TÍCH HỢP DỮ LIỆU MÔI TRƯỜNG")
    logger.info("=" * 60)
    
    # Tạo thư mục cần thiết
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    results = {}
    
    # Test 1: Environmental APIs
    results['environmental_apis'] = test_environmental_apis()
    
    # Test 2: Feature Engineering
    results['feature_engineering'] = test_feature_engineering()
    
    # Test 3: MODIS Enhancement
    results['modis_enhancement'] = test_modis_enhancement()
    
    # Test 4: Model with Enhanced Features
    results['model_enhanced'] = test_model_with_enhanced_features()
    
    # Summary
    logger.info("=" * 60)
    logger.info("📊 KẾT QUẢ TEST:")
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        logger.info(f"{test_name.upper()}: {status}")
    
    total_passed = sum(results.values())
    total_tests = len(results)
    
    logger.info(f"TỔNG KẾT: {total_passed}/{total_tests} tests passed")
    
    if total_passed == total_tests:
        logger.info("🎉 TẤT CẢ TESTS ĐỀU THÀNH CÔNG!")
        logger.info("Hệ thống đã sẵn sàng để sử dụng với dữ liệu môi trường.")
    else:
        logger.warning("⚠️ MỘT SỐ TESTS THẤT BẠI")
        logger.info("Vui lòng kiểm tra lại cấu hình và API keys")
    
    return results

if __name__ == "__main__":
    main()
