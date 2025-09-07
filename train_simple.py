#!/usr/bin/env python3
"""
Script huấn luyện đơn giản mô hình LSTM
"""

import sys
import os
sys.path.append('src')

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

from data_processing.modis_processor import MODISProcessor
from models.lstm_fire_model import LSTMFirePredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Main training function"""
    logger.info("🔥 BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH LSTM ĐƠN GIẢN")
    logger.info("=" * 60)
    
    try:
        # 1. Load dữ liệu MODIS (không có environmental data)
        logger.info("=== BƯỚC 1: LOAD DỮ LIỆU MODIS ===")
        processor = MODISProcessor('data/', enhance_with_environmental=False)
        
        fire_data = processor.load_modis_data()
        logger.info(f"✅ Đã load {len(fire_data)} điểm cháy MODIS")
        
        # 2. Tiền xử lý dữ liệu
        logger.info("=== BƯỚC 2: TIỀN XỬ LÝ DỮ LIỆU ===")
        processed_data = processor.preprocess_fire_data()
        logger.info(f"✅ Đã tiền xử lý {len(processed_data)} điểm cháy")
        
        # 3. Tạo temporal features
        logger.info("=== BƯỚC 3: TẠO TEMPORAL FEATURES ===")
        temporal_features = processor.create_temporal_features(time_window=30)
        logger.info(f"✅ Đã tạo {len(temporal_features)} temporal features")
        
        if len(temporal_features) == 0:
            logger.error("❌ Không có dữ liệu temporal để training")
            return
        
        # 4. Tạo risk labels
        logger.info("=== BƯỚC 4: TẠO RISK LABELS ===")
        # Tạo risk labels dựa trên fire_count
        q25 = temporal_features['fire_count'].quantile(0.25)
        q50 = temporal_features['fire_count'].quantile(0.5)
        q75 = temporal_features['fire_count'].quantile(0.75)
        
        def assign_risk_level(count):
            if count <= q25:
                return 0  # Thấp
            elif count <= q50:
                return 0.25  # Trung bình thấp
            elif count <= q75:
                return 0.75  # Cao
            else:
                return 1  # Rất cao
        
        temporal_features['fire_risk'] = temporal_features['fire_count'].apply(assign_risk_level)
        temporal_features['fire_risk_binary'] = (temporal_features['fire_count'] > q50).astype(int)
        
        logger.info(f"✅ Đã tạo risk labels")
        logger.info(f"   Thấp: {len(temporal_features[temporal_features['fire_risk'] <= 0.25])}")
        logger.info(f"   Trung bình: {len(temporal_features[(temporal_features['fire_risk'] > 0.25) & (temporal_features['fire_risk'] <= 0.75)])}")
        logger.info(f"   Cao: {len(temporal_features[temporal_features['fire_risk'] > 0.75])}")
        
        # 5. Khởi tạo mô hình
        logger.info("=== BƯỚC 5: KHỞI TẠO MÔ HÌNH ===")
        predictor = LSTMFirePredictor(sequence_length=10, n_features=13)
        model = predictor.build_model(lstm_units=[32, 16], dropout_rate=0.2)
        logger.info("✅ Đã xây dựng mô hình LSTM")
        
        # 6. Chuẩn bị dữ liệu training
        logger.info("=== BƯỚC 6: CHUẨN BỊ DỮ LIỆU TRAINING ===")
        X, y = predictor.prepare_data(temporal_features, target_column='fire_risk')
        logger.info(f"✅ Đã chuẩn bị {len(X)} sequences cho training")
        
        if len(X) == 0:
            logger.error("❌ Không có dữ liệu để training")
            return
        
        # 7. Huấn luyện mô hình
        logger.info("=== BƯỚC 7: HUẤN LUYỆN MÔ HÌNH ===")
        results = predictor.train(
            X, y,
            validation_split=0.2,
            epochs=50,  # Giảm epochs để test nhanh
            batch_size=16,
            model_path="models/simple_lstm_model.h5"
        )
        
        logger.info(f"✅ Hoàn thành training!")
        logger.info(f"   Validation R²: {results['metrics']['val_r2']:.4f}")
        logger.info(f"   Validation MAE: {results['metrics']['val_mae']:.4f}")
        
        # 8. Lưu mô hình
        logger.info("=== BƯỚC 8: LƯU MÔ HÌNH ===")
        predictor.save_model("models/simple_lstm_model.h5", "models/simple_scalers")
        logger.info("✅ Đã lưu mô hình và scalers")
        
        logger.info("🎉 HOÀN THÀNH HUẤN LUYỆN!")
        logger.info("Mô hình đã được lưu tại: models/simple_lstm_model.h5")
        
    except Exception as e:
        logger.error(f"❌ Lỗi trong quá trình training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

