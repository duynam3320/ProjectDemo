"""
Mô hình LSTM cho dự đoán nguy cơ cháy rừng
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import logging
from typing import Tuple, Dict, List
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LSTMFirePredictor:
    """Class mô hình LSTM dự đoán nguy cơ cháy rừng"""
    
    def __init__(self, sequence_length: int = 30, n_features: int = 10):
        """
        Khởi tạo mô hình LSTM
        
        Args:
            sequence_length: Độ dài chuỗi thời gian (số ngày)
            n_features: Số lượng features đầu vào
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.scaler = MinMaxScaler()
        self.feature_scaler = StandardScaler()
        self.history = None
        
    def create_sequences(self, data: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Tạo sequences cho LSTM
        
        Args:
            data: Dữ liệu features
            target: Dữ liệu target
            
        Returns:
            Tuple (X, y) - sequences và targets
        """
        X, y = [], []
        
        for i in range(self.sequence_length, len(data)):
            X.append(data[i-self.sequence_length:i])
            y.append(target[i])
        
        return np.array(X), np.array(y)
    
    def build_model(self, lstm_units: List[int] = [64, 32], dropout_rate: float = 0.2) -> Sequential:
        """
        Xây dựng kiến trúc mô hình LSTM
        
        Args:
            lstm_units: Số units cho mỗi layer LSTM
            dropout_rate: Tỷ lệ dropout
            
        Returns:
            Mô hình LSTM đã compile
        """
        model = Sequential()
        
        # LSTM layers
        for i, units in enumerate(lstm_units):
            return_sequences = i < len(lstm_units) - 1
            
            if i == 0:
                model.add(LSTM(
                    units=units,
                    return_sequences=return_sequences,
                    input_shape=(self.sequence_length, self.n_features)
                ))
            else:
                model.add(LSTM(
                    units=units,
                    return_sequences=return_sequences
                ))
            
            model.add(BatchNormalization())
            model.add(Dropout(dropout_rate))
        
        # Dense layers
        model.add(Dense(32, activation='relu'))
        model.add(Dropout(dropout_rate))
        model.add(Dense(16, activation='relu'))
        model.add(Dropout(dropout_rate))
        
        # Output layer
        model.add(Dense(1, activation='sigmoid'))  # Risk probability 0-1
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        self.model = model
        logger.info("Đã xây dựng mô hình LSTM")
        
        return model
    
    def prepare_data(self, df: pd.DataFrame, target_column: str = 'fire_risk') -> Tuple[np.ndarray, np.ndarray]:
        """
        Chuẩn bị dữ liệu cho training
        
        Args:
            df: DataFrame chứa dữ liệu
            target_column: Tên cột target
            
        Returns:
            Tuple (X, y) - dữ liệu đã chuẩn hóa
        """
        # Chọn features cơ bản
        basic_features = [
            'fire_count', 'avg_confidence', 'avg_frp', 'max_frp', 'total_frp',
            'fire_count_lag_1', 'fire_count_lag_7', 'avg_frp_lag_1',
            'fire_count_rolling_7', 'fire_count_rolling_std_7',
            'month', 'day_of_year', 'is_weekend'
        ]
        
        # Thêm features môi trường nếu có
        environmental_features = [
            'temperature_avg', 'humidity_avg', 'wind_speed_avg', 'precipitation',
            'elevation', 'land_cover_code', 'fwi', 'drought_index', 
            'vegetation_stress', 'topographic_risk', 'land_cover_susceptibility',
            'combined_fire_risk'
        ]
        
        # Kết hợp tất cả features
        feature_columns = basic_features + environmental_features
        
        # Lọc features có sẵn
        available_features = [col for col in feature_columns if col in df.columns]
        logger.info(f"Sử dụng features: {available_features}")
        
        # Chuẩn hóa features
        X = df[available_features].values
        X_scaled = self.feature_scaler.fit_transform(X)
        
        # Tạo target (nếu chưa có)
        if target_column not in df.columns:
            # Tạo target dựa trên fire_count (nguy cơ cao nếu > threshold)
            threshold = df['fire_count'].quantile(0.8)
            y = (df['fire_count'] > threshold).astype(int)
        else:
            y = df[target_column].values
        
        # Chuẩn hóa target
        y_scaled = self.scaler.fit_transform(y.reshape(-1, 1)).flatten()
        
        # Tạo sequences
        X_seq, y_seq = self.create_sequences(X_scaled, y_scaled)
        
        logger.info(f"Đã chuẩn bị {len(X_seq)} sequences")
        
        return X_seq, y_seq
    
    def train(self, X: np.ndarray, y: np.ndarray, 
              validation_split: float = 0.2, epochs: int = 100,
              batch_size: int = 32, model_path: str = "models/lstm_fire_model.h5") -> Dict:
        """
        Huấn luyện mô hình
        
        Args:
            X: Features sequences
            y: Target sequences
            validation_split: Tỷ lệ validation
            epochs: Số epochs
            batch_size: Batch size
            model_path: Đường dẫn lưu mô hình
            
        Returns:
            Dictionary chứa history và metrics
        """
        if self.model is None:
            self.build_model()
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, shuffle=False
        )
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            ),
            ModelCheckpoint(
                model_path,
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate model
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)
        
        metrics = {
            'train_mse': mean_squared_error(y_train, train_pred),
            'val_mse': mean_squared_error(y_val, val_pred),
            'train_mae': mean_absolute_error(y_train, train_pred),
            'val_mae': mean_absolute_error(y_val, val_pred),
            'train_r2': r2_score(y_train, train_pred),
            'val_r2': r2_score(y_val, val_pred)
        }
        
        logger.info(f"Training completed. Validation R²: {metrics['val_r2']:.4f}")
        
        return {
            'history': self.history.history,
            'metrics': metrics
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Dự đoán nguy cơ cháy rừng
        
        Args:
            X: Features sequences
            
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Mô hình chưa được train. Gọi train() trước.")
        
        predictions = self.model.predict(X)
        return predictions
    
    def predict_risk_level(self, X: np.ndarray) -> List[str]:
        """
        Dự đoán mức độ nguy cơ
        
        Args:
            X: Features sequences
            
        Returns:
            List mức độ nguy cơ
        """
        predictions = self.predict(X)
        risk_levels = []
        
        for pred in predictions:
            if pred < 0.3:
                risk_levels.append("Thấp")
            elif pred < 0.6:
                risk_levels.append("Trung bình")
            elif pred < 0.8:
                risk_levels.append("Cao")
            else:
                risk_levels.append("Rất cao")
        
        return risk_levels
    
    def save_model(self, model_path: str, scaler_path: str):
        """
        Lưu mô hình và scaler
        
        Args:
            model_path: Đường dẫn lưu mô hình
            scaler_path: Đường dẫn lưu scaler
        """
        if self.model is None:
            raise ValueError("Mô hình chưa được train")
        
        # Tạo thư mục nếu chưa có
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        
        # Lưu mô hình
        self.model.save(model_path)
        
        # Lưu scalers
        joblib.dump(self.scaler, f"{scaler_path}_target_scaler.pkl")
        joblib.dump(self.feature_scaler, f"{scaler_path}_feature_scaler.pkl")
        
        logger.info(f"Đã lưu mô hình tại {model_path}")
    
    def load_model(self, model_path: str, scaler_path: str):
        """
        Load mô hình và scaler
        
        Args:
            model_path: Đường dẫn mô hình
            scaler_path: Đường dẫn scaler
        """
        # Load mô hình
        self.model = tf.keras.models.load_model(model_path)
        
        # Load scalers
        self.scaler = joblib.load(f"{scaler_path}_target_scaler.pkl")
        self.feature_scaler = joblib.load(f"{scaler_path}_feature_scaler.pkl")
        
        logger.info(f"Đã load mô hình từ {model_path}")

if __name__ == "__main__":
    # Test script
    predictor = LSTMFirePredictor()
    model = predictor.build_model()
    print(model.summary())
