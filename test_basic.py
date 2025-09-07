#!/usr/bin/env python3
"""
Test cơ bản để kiểm tra hệ thống
"""

import sys
import os
sys.path.append('src')

def test_basic_imports():
    """Test import các module cơ bản"""
    print("=== TEST BASIC IMPORTS ===")
    
    try:
        import pandas as pd
        import numpy as np
        print("✅ Pandas và NumPy OK")
    except Exception as e:
        print(f"❌ Lỗi import pandas/numpy: {e}")
        return False
    
    try:
        import tensorflow as tf
        print("✅ TensorFlow OK")
    except Exception as e:
        print(f"❌ Lỗi import tensorflow: {e}")
        return False
    
    return True

def test_modis_processor():
    """Test MODIS Processor"""
    print("\n=== TEST MODIS PROCESSOR ===")
    
    try:
        from data_processing.modis_processor import MODISProcessor
        print("✅ MODIS Processor import OK")
        
        # Test khởi tạo
        processor = MODISProcessor('data/')
        print("✅ MODIS Processor khởi tạo OK")
        
        # Test load dữ liệu
        data = processor.load_modis_data()
        print(f"✅ Đã load {len(data)} điểm cháy MODIS")
        
        # Test tiền xử lý
        processed = processor.preprocess_fire_data()
        print(f"✅ Đã tiền xử lý {len(processed)} điểm cháy")
        
        return True
        
    except Exception as e:
        print(f"❌ Lỗi MODIS Processor: {e}")
        return False

def test_environmental_data():
    """Test Environmental Data"""
    print("\n=== TEST ENVIRONMENTAL DATA ===")
    
    try:
        from data_processing.environmental_data import EnvironmentalDataFetcher
        print("✅ Environmental Data Fetcher import OK")
        
        # Test khởi tạo
        fetcher = EnvironmentalDataFetcher()
        print("✅ Environmental Data Fetcher khởi tạo OK")
        
        # Test với một điểm
        test_lat, test_lon = 10.8231, 106.6297
        weather_data = fetcher.get_weather_data_openmeteo(test_lat, test_lon)
        print(f"✅ Đã lấy dữ liệu thời tiết: {weather_data.get('temperature_avg', 'N/A')}°C")
        
        return True
        
    except Exception as e:
        print(f"❌ Lỗi Environmental Data: {e}")
        return False

def test_lstm_model():
    """Test LSTM Model"""
    print("\n=== TEST LSTM MODEL ===")
    
    try:
        from models.lstm_fire_model import LSTMFirePredictor
        print("✅ LSTM Model import OK")
        
        # Test khởi tạo
        predictor = LSTMFirePredictor(sequence_length=10, n_features=13)
        print("✅ LSTM Model khởi tạo OK")
        
        # Test build model
        model = predictor.build_model(lstm_units=[32, 16], dropout_rate=0.2)
        print("✅ LSTM Model build OK")
        
        return True
        
    except Exception as e:
        print(f"❌ Lỗi LSTM Model: {e}")
        return False

def main():
    """Main test function"""
    print("🔥 BẮT ĐẦU TEST HỆ THỐNG DỰ ĐOÁN NGUY CƠ CHÁY RỪNG")
    print("=" * 60)
    
    results = {}
    
    # Test 1: Basic imports
    results['basic_imports'] = test_basic_imports()
    
    # Test 2: MODIS Processor
    results['modis_processor'] = test_modis_processor()
    
    # Test 3: Environmental Data
    results['environmental_data'] = test_environmental_data()
    
    # Test 4: LSTM Model
    results['lstm_model'] = test_lstm_model()
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 KẾT QUẢ TEST:")
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name.upper()}: {status}")
    
    total_passed = sum(results.values())
    total_tests = len(results)
    
    print(f"\nTỔNG KẾT: {total_passed}/{total_tests} tests passed")
    
    if total_passed == total_tests:
        print("🎉 TẤT CẢ TESTS ĐỀU THÀNH CÔNG!")
        print("Hệ thống đã sẵn sàng để sử dụng!")
    else:
        print("⚠️ MỘT SỐ TESTS THẤT BẠI")
        print("Vui lòng kiểm tra lại cấu hình")
    
    return results

if __name__ == "__main__":
    main()

