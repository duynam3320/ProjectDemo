"""
Demo script để test hệ thống dự đoán nguy cơ cháy rừng
"""

import os
import sys
import logging
import requests
import time
import json
from datetime import datetime, timedelta

# Thêm path để import modules
sys.path.append('src')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_data_processing():
    """Test xử lý dữ liệu MODIS"""
    logger.info("=== TEST XỬ LÝ DỮ LIỆU ===")
    
    try:
        from data_processing.modis_processor import MODISProcessor
        
        # Test processor
        processor = MODISProcessor("data/")
        fire_data = processor.load_modis_data()
        processed_data = processor.preprocess_fire_data()
        
        logger.info(f"✅ Đã xử lý {len(processed_data)} điểm cháy")
        
        # Test temporal features
        temporal_features = processor.create_temporal_features()
        logger.info(f"✅ Đã tạo {len(temporal_features)} temporal features")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Lỗi xử lý dữ liệu: {e}")
        return False

def test_model_training():
    """Test huấn luyện mô hình"""
    logger.info("=== TEST HUẤN LUYỆN MÔ HÌNH ===")
    
    try:
        from models.lstm_fire_model import LSTMFirePredictor
        import pandas as pd
        import numpy as np
        
        # Tạo dữ liệu mẫu cho training
        np.random.seed(42)
        n_samples = 100
        
        # Tạo features
        features = {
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
        
        df = pd.DataFrame(features)
        
        # Tạo target
        df['fire_risk'] = (df['fire_count'] > 2).astype(float)
        
        # Test model
        predictor = LSTMFirePredictor(sequence_length=10, n_features=13)
        model = predictor.build_model(lstm_units=[32, 16], dropout_rate=0.2)
        
        logger.info("✅ Đã xây dựng mô hình LSTM")
        
        # Test training với dữ liệu nhỏ
        X, y = predictor.prepare_data(df, target_column='fire_risk')
        
        if len(X) > 0:
            results = predictor.train(
                X, y,
                validation_split=0.2,
                epochs=5,  # Chỉ 5 epochs để test nhanh
                batch_size=16,
                model_path="models/test_model.h5"
            )
            
            logger.info(f"✅ Hoàn thành training. Validation R²: {results['metrics']['val_r2']:.4f}")
            
            # Test prediction
            test_pred = predictor.predict(X[:5])
            logger.info(f"✅ Test prediction: {test_pred.flatten()}")
            
            return True
        else:
            logger.warning("Không đủ dữ liệu để training")
            return False
        
    except Exception as e:
        logger.error(f"❌ Lỗi training mô hình: {e}")
        return False

def test_api():
    """Test API endpoints"""
    logger.info("=== TEST API ===")
    
    try:
        # Import và start API server trong background
        import subprocess
        import threading
        
        def start_server():
            os.system("python src/api/main.py")
        
        # Start server
        server_thread = threading.Thread(target=start_server)
        server_thread.daemon = True
        server_thread.start()
        
        # Wait for server to start
        time.sleep(5)
        
        base_url = "http://localhost:8000"
        
        # Test health endpoint
        response = requests.get(f"{base_url}/api/health", timeout=10)
        if response.status_code == 200:
            logger.info("✅ Health check passed")
        else:
            logger.error("❌ Health check failed")
            return False
        
        # Test predict endpoint
        predict_data = {
            "lat": 10.8231,
            "lon": 106.6297,
            "date": "2024-01-15",
            "features": {
                "fire_count": 2,
                "avg_confidence": 0.7,
                "avg_frp": 15.5
            }
        }
        
        response = requests.post(
            f"{base_url}/api/predict",
            json=predict_data,
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            logger.info(f"✅ Prediction successful: {result['risk_level']}")
        else:
            logger.error(f"❌ Prediction failed: {response.status_code}")
            return False
        
        # Test dashboard data
        response = requests.get(f"{base_url}/api/dashboard-data", timeout=10)
        if response.status_code == 200:
            data = response.json()
            logger.info(f"✅ Dashboard data: {data['total_fires']} fires")
        else:
            logger.error("❌ Dashboard data failed")
            return False
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Lỗi test API: {e}")
        return False

def test_dashboard():
    """Test dashboard interface"""
    logger.info("=== TEST DASHBOARD ===")
    
    try:
        base_url = "http://localhost:8000"
        
        # Test main page
        response = requests.get(base_url, timeout=10)
        if response.status_code == 200:
            logger.info("✅ Dashboard page accessible")
            
            # Check if page contains expected elements
            content = response.text
            if "Fire Risk Dashboard" in content and "map" in content:
                logger.info("✅ Dashboard contains expected elements")
                return True
            else:
                logger.error("❌ Dashboard missing expected elements")
                return False
        else:
            logger.error("❌ Dashboard page not accessible")
            return False
        
    except Exception as e:
        logger.error(f"❌ Lỗi test dashboard: {e}")
        return False

def run_full_demo():
    """Chạy demo đầy đủ"""
    logger.info("🔥 BẮT ĐẦU DEMO HỆ THỐNG DỰ ĐOÁN NGUY CƠ CHÁY RỪNG")
    logger.info("=" * 60)
    
    # Tạo thư mục cần thiết
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    results = {}
    
    # Test 1: Data Processing
    results['data_processing'] = test_data_processing()
    
    # Test 2: Model Training
    results['model_training'] = test_model_training()
    
    # Test 3: API
    results['api'] = test_api()
    
    # Test 4: Dashboard
    results['dashboard'] = test_dashboard()
    
    # Summary
    logger.info("=" * 60)
    logger.info("📊 KẾT QUẢ DEMO:")
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        logger.info(f"{test_name.upper()}: {status}")
    
    total_passed = sum(results.values())
    total_tests = len(results)
    
    logger.info(f"TỔNG KẾT: {total_passed}/{total_tests} tests passed")
    
    if total_passed == total_tests:
        logger.info("🎉 TẤT CẢ TESTS ĐỀU THÀNH CÔNG!")
        logger.info("Hệ thống đã sẵn sàng để sử dụng.")
        logger.info("Truy cập http://localhost:8000 để xem dashboard")
    else:
        logger.warning("⚠️ MỘT SỐ TESTS THẤT BẠI")
        logger.info("Vui lòng kiểm tra lại cấu hình và dependencies")
    
    return results

if __name__ == "__main__":
    run_full_demo()
