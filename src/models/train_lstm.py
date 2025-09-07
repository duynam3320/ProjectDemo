"""
Script huấn luyện mô hình LSTM cho dự đoán nguy cơ cháy rừng
"""

import pandas as pd
import numpy as np
import os
import sys
import logging
from datetime import datetime
from typing import Optional
import matplotlib.pyplot as plt
import seaborn as sns

# Thêm path để import modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from data_processing.modis_processor import MODISProcessor
from models.lstm_fire_model import LSTMFirePredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_and_prepare_data(data_path: str, enhance_environmental: bool = True, 
                         sample_size: Optional[int] = None) -> pd.DataFrame:
    """
    Load và chuẩn bị dữ liệu cho training
    
    Args:
        data_path: Đường dẫn đến dữ liệu MODIS
        enhance_environmental: Có tăng cường với dữ liệu môi trường không
        sample_size: Số lượng điểm để xử lý (None = tất cả)
        
    Returns:
        DataFrame đã được chuẩn bị
    """
    logger.info("Bắt đầu load và xử lý dữ liệu...")
    
    # Khởi tạo processor
    processor = MODISProcessor(data_path, enhance_with_environmental=enhance_environmental)
    
    # Load dữ liệu MODIS
    fire_data = processor.load_modis_data()
    
    # Tiền xử lý dữ liệu
    processed_data = processor.preprocess_fire_data()
    
    if enhance_environmental:
        # Tăng cường với dữ liệu môi trường
        logger.info("Tăng cường dữ liệu với thông tin môi trường...")
        enhanced_data = processor.enhance_with_environmental_data(sample_size=sample_size)
        
        # Tạo temporal features từ dữ liệu đã tăng cường
        temporal_features = processor.create_temporal_features(time_window=30)
        
        logger.info(f"Đã chuẩn bị {len(temporal_features)} records với dữ liệu môi trường")
        logger.info(f"Features có sẵn: {processor.get_enhanced_features()}")
        
        return temporal_features
    else:
        # Tạo temporal features từ dữ liệu cơ bản
        temporal_features = processor.create_temporal_features(time_window=30)
        
        logger.info(f"Đã chuẩn bị {len(temporal_features)} records (không có dữ liệu môi trường)")
        
        return temporal_features

def create_risk_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tạo labels nguy cơ cháy rừng
    
    Args:
        df: DataFrame chứa dữ liệu
        
    Returns:
        DataFrame với cột fire_risk
    """
    # Tạo risk labels dựa trên fire_count
    # Sử dụng quantile để phân loại
    q25 = df['fire_count'].quantile(0.25)
    q50 = df['fire_count'].quantile(0.5)
    q75 = df['fire_count'].quantile(0.75)
    
    def assign_risk_level(count):
        if count <= q25:
            return 0  # Thấp
        elif count <= q50:
            return 0.25  # Trung bình thấp
        elif count <= q75:
            return 0.75  # Cao
        else:
            return 1  # Rất cao
    
    df['fire_risk'] = df['fire_count'].apply(assign_risk_level)
    
    # Thêm binary risk (0 hoặc 1)
    df['fire_risk_binary'] = (df['fire_count'] > q50).astype(int)
    
    logger.info(f"Phân phối risk levels:")
    logger.info(f"Thấp (0-0.25): {len(df[df['fire_risk'] <= 0.25])}")
    logger.info(f"Trung bình (0.25-0.75): {len(df[(df['fire_risk'] > 0.25) & (df['fire_risk'] <= 0.75)])}")
    logger.info(f"Cao (0.75-1): {len(df[df['fire_risk'] > 0.75])}")
    
    return df

def plot_training_history(history, save_path: str = "models/training_history.png"):
    """
    Vẽ biểu đồ training history
    
    Args:
        history: Training history từ model.fit()
        save_path: Đường dẫn lưu biểu đồ
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history['loss'], label='Training Loss')
    axes[0, 0].plot(history['val_loss'], label='Validation Loss')
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    
    # Accuracy
    axes[0, 1].plot(history['accuracy'], label='Training Accuracy')
    axes[0, 1].plot(history['val_accuracy'], label='Validation Accuracy')
    axes[0, 1].set_title('Model Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    
    # Precision
    axes[1, 0].plot(history['precision'], label='Training Precision')
    axes[1, 0].plot(history['val_precision'], label='Validation Precision')
    axes[1, 0].set_title('Model Precision')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Precision')
    axes[1, 0].legend()
    
    # Recall
    axes[1, 1].plot(history['recall'], label='Training Recall')
    axes[1, 1].plot(history['val_recall'], label='Validation Recall')
    axes[1, 1].set_title('Model Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    logger.info(f"Đã lưu training history tại {save_path}")

def evaluate_model(predictor: LSTMFirePredictor, X_test: np.ndarray, y_test: np.ndarray):
    """
    Đánh giá mô hình
    
    Args:
        predictor: Mô hình đã train
        X_test: Test features
        y_test: Test targets
    """
    # Predictions
    y_pred = predictor.predict(X_test)
    
    # Metrics
    from sklearn.metrics import classification_report, confusion_matrix
    
    # Binary predictions
    y_pred_binary = (y_pred > 0.5).astype(int)
    y_test_binary = (y_test > 0.5).astype(int)
    
    print("\n=== EVALUATION RESULTS ===")
    print(f"Test R² Score: {r2_score(y_test, y_pred):.4f}")
    print(f"Test MAE: {mean_absolute_error(y_test, y_pred):.4f}")
    print(f"Test MSE: {mean_squared_error(y_test, y_pred):.4f}")
    
    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test_binary, y_pred_binary, 
                              target_names=['Low Risk', 'High Risk']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test_binary, y_pred_binary)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Low Risk', 'High Risk'],
                yticklabels=['Low Risk', 'High Risk'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('models/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main training function"""
    # Cấu hình
    DATA_PATH = "data/"  # Đường dẫn đến dữ liệu MODIS
    MODEL_PATH = "models/lstm_fire_model.h5"
    SCALER_PATH = "models/scalers"
    ENHANCE_ENVIRONMENTAL = True  # Có tăng cường với dữ liệu môi trường không
    SAMPLE_SIZE = 100  # Số điểm để xử lý (None = tất cả)
    
    # Tạo thư mục models nếu chưa có
    os.makedirs("models", exist_ok=True)
    
    try:
        # 1. Load và chuẩn bị dữ liệu
        logger.info("=== BƯỚC 1: LOAD VÀ CHUẨN BỊ DỮ LIỆU ===")
        df = load_and_prepare_data(DATA_PATH, 
                                 enhance_environmental=ENHANCE_ENVIRONMENTAL,
                                 sample_size=SAMPLE_SIZE)
        
        # 2. Tạo risk labels
        logger.info("=== BƯỚC 2: TẠO RISK LABELS ===")
        df = create_risk_labels(df)
        
        # 3. Khởi tạo mô hình
        logger.info("=== BƯỚC 3: KHỞI TẠO MÔ HÌNH ===")
        predictor = LSTMFirePredictor(sequence_length=30, n_features=13)
        
        # 4. Chuẩn bị dữ liệu cho training
        logger.info("=== BƯỚC 4: CHUẨN BỊ DỮ LIỆU TRAINING ===")
        X, y = predictor.prepare_data(df, target_column='fire_risk')
        
        # 5. Huấn luyện mô hình
        logger.info("=== BƯỚC 5: HUẤN LUYỆN MÔ HÌNH ===")
        results = predictor.train(
            X, y,
            validation_split=0.2,
            epochs=100,
            batch_size=32,
            model_path=MODEL_PATH
        )
        
        # 6. Vẽ biểu đồ training history
        logger.info("=== BƯỚC 6: VẼ BIỂU ĐỒ TRAINING HISTORY ===")
        plot_training_history(results['history'])
        
        # 7. Đánh giá mô hình
        logger.info("=== BƯỚC 7: ĐÁNH GIÁ MÔ HÌNH ===")
        # Split test data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=False
        )
        evaluate_model(predictor, X_test, y_test)
        
        # 8. Lưu mô hình
        logger.info("=== BƯỚC 8: LƯU MÔ HÌNH ===")
        predictor.save_model(MODEL_PATH, SCALER_PATH)
        
        logger.info("=== HOÀN THÀNH HUẤN LUYỆN ===")
        logger.info(f"Mô hình đã được lưu tại: {MODEL_PATH}")
        logger.info(f"Scalers đã được lưu tại: {SCALER_PATH}")
        
    except Exception as e:
        logger.error(f"Lỗi trong quá trình training: {e}")
        raise

if __name__ == "__main__":
    main()
