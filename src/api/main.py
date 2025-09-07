"""
FastAPI Backend cho Dashboard Dự đoán Nguy cơ Cháy rừng
"""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timedelta
import logging

# Thêm path để import modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.lstm_fire_model import LSTMFirePredictor
from data_processing.modis_processor import MODISProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Khởi tạo FastAPI app
app = FastAPI(
    title="Fire Risk Prediction API",
    description="API dự đoán nguy cơ cháy rừng sử dụng LSTM",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
predictor = None
processor = None

# Pydantic models
class FireRiskRequest(BaseModel):
    """Request model cho dự đoán nguy cơ cháy rừng"""
    lat: float
    lon: float
    date: str
    features: Optional[Dict] = None

class FireRiskResponse(BaseModel):
    """Response model cho dự đoán nguy cơ cháy rừng"""
    risk_level: str
    risk_score: float
    confidence: float
    recommendations: List[str]

class FireDataPoint(BaseModel):
    """Model cho điểm cháy rừng"""
    lat: float
    lon: float
    date: str
    confidence: float
    frp: float
    risk_level: str

class DashboardData(BaseModel):
    """Model cho dữ liệu dashboard"""
    total_fires: int
    high_risk_areas: int
    risk_distribution: Dict[str, int]
    recent_fires: List[FireDataPoint]
    risk_map_data: List[Dict]

# Dependency để load mô hình
async def get_predictor():
    """Load mô hình LSTM"""
    global predictor
    if predictor is None:
        try:
            predictor = LSTMFirePredictor()
            predictor.load_model(
                "models/lstm_fire_model.h5",
                "models/scalers"
            )
            logger.info("Đã load mô hình LSTM")
        except Exception as e:
            logger.error(f"Lỗi khi load mô hình: {e}")
            raise HTTPException(status_code=500, detail="Không thể load mô hình")
    return predictor

async def get_processor():
    """Load MODIS processor"""
    global processor
    if processor is None:
        try:
            processor = MODISProcessor("data/")
            processor.load_modis_data()
            processor.preprocess_fire_data()
            logger.info("Đã load MODIS processor")
        except Exception as e:
            logger.error(f"Lỗi khi load processor: {e}")
            raise HTTPException(status_code=500, detail="Không thể load dữ liệu MODIS")
    return processor

# API Endpoints
@app.get("/", response_class=HTMLResponse)
async def root():
    """Trang chủ dashboard"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Fire Risk Dashboard</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.7.1/dist/leaflet.css" />
    </head>
    <body>
        <nav class="navbar navbar-dark bg-dark">
            <div class="container-fluid">
                <span class="navbar-brand mb-0 h1">🔥 Fire Risk Dashboard</span>
            </div>
        </nav>
        
        <div class="container-fluid mt-4">
            <div class="row">
                <div class="col-md-3">
                    <div class="card">
                        <div class="card-header">
                            <h5>Thống kê</h5>
                        </div>
                        <div class="card-body">
                            <div id="stats"></div>
                        </div>
                    </div>
                </div>
                
                <div class="col-md-9">
                    <div class="card">
                        <div class="card-header">
                            <h5>Bản đồ Nguy cơ Cháy rừng</h5>
                        </div>
                        <div class="card-body">
                            <div id="map" style="height: 500px;"></div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        
        <script src="https://unpkg.com/leaflet@1.7.1/dist/leaflet.js"></script>
        <script>
            // Initialize map
            var map = L.map('map').setView([10.8231, 106.6297], 6);
            
            L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
                attribution: '© OpenStreetMap contributors'
            }).addTo(map);
            
            // Load dashboard data
            fetch('/api/dashboard-data')
                .then(response => response.json())
                .then(data => {
                    // Update stats
                    document.getElementById('stats').innerHTML = `
                        <p><strong>Tổng số điểm cháy:</strong> ${data.total_fires}</p>
                        <p><strong>Khu vực nguy cơ cao:</strong> ${data.high_risk_areas}</p>
                        <p><strong>Phân bố nguy cơ:</strong></p>
                        <ul>
                            <li>Thấp: ${data.risk_distribution.low}</li>
                            <li>Trung bình: ${data.risk_distribution.medium}</li>
                            <li>Cao: ${data.risk_distribution.high}</li>
                            <li>Rất cao: ${data.risk_distribution.very_high}</li>
                        </ul>
                    `;
                    
                    // Add fire points to map
                    data.recent_fires.forEach(fire => {
                        var color = fire.risk_level === 'Rất cao' ? 'red' : 
                                   fire.risk_level === 'Cao' ? 'orange' : 
                                   fire.risk_level === 'Trung bình' ? 'yellow' : 'green';
                        
                        L.circleMarker([fire.lat, fire.lon], {
                            color: color,
                            fillColor: color,
                            fillOpacity: 0.7,
                            radius: 5
                        }).addTo(map).bindPopup(`
                            <b>Điểm cháy</b><br>
                            Ngày: ${fire.date}<br>
                            Nguy cơ: ${fire.risk_level}<br>
                            Confidence: ${fire.confidence}
                        `);
                    });
                });
        </script>
    </body>
    </html>
    """

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now()}

@app.post("/api/predict", response_model=FireRiskResponse)
async def predict_fire_risk(
    request: FireRiskRequest,
    model: LSTMFirePredictor = Depends(get_predictor)
):
    """Dự đoán nguy cơ cháy rừng cho một vị trí cụ thể"""
    try:
        # Tạo features từ request
        features = request.features or {}
        
        # Tạo input data
        input_data = np.array([[
            features.get('fire_count', 0),
            features.get('avg_confidence', 0.5),
            features.get('avg_frp', 0),
            features.get('max_frp', 0),
            features.get('total_frp', 0),
            features.get('fire_count_lag_1', 0),
            features.get('fire_count_lag_7', 0),
            features.get('avg_frp_lag_1', 0),
            features.get('fire_count_rolling_7', 0),
            features.get('fire_count_rolling_std_7', 0),
            datetime.strptime(request.date, '%Y-%m-%d').month,
            datetime.strptime(request.date, '%Y-%m-%d').timetuple().tm_yday,
            1 if datetime.strptime(request.date, '%Y-%m-%d').weekday() >= 5 else 0
        ]])
        
        # Reshape cho LSTM (sequence_length=1, n_features=13)
        input_data = input_data.reshape(1, 1, 13)
        
        # Dự đoán
        prediction = model.predict(input_data)[0][0]
        
        # Xác định mức độ nguy cơ
        if prediction < 0.3:
            risk_level = "Thấp"
            recommendations = [
                "Duy trì cảnh giác thường xuyên",
                "Theo dõi điều kiện thời tiết"
            ]
        elif prediction < 0.6:
            risk_level = "Trung bình"
            recommendations = [
                "Tăng cường giám sát",
                "Chuẩn bị phương tiện chữa cháy",
                "Thông báo cho cộng đồng"
            ]
        elif prediction < 0.8:
            risk_level = "Cao"
            recommendations = [
                "Triển khai đội chữa cháy",
                "Sơ tán dân cư nếu cần",
                "Thông báo khẩn cấp",
                "Chuẩn bị máy bay chữa cháy"
            ]
        else:
            risk_level = "Rất cao"
            recommendations = [
                "Báo động đỏ",
                "Sơ tán khẩn cấp",
                "Triển khai tất cả lực lượng",
                "Yêu cầu hỗ trợ từ trung ương"
            ]
        
        return FireRiskResponse(
            risk_level=risk_level,
            risk_score=float(prediction),
            confidence=0.85,  # Placeholder
            recommendations=recommendations
        )
        
    except Exception as e:
        logger.error(f"Lỗi khi dự đoán: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/dashboard-data", response_model=DashboardData)
async def get_dashboard_data(
    processor: MODISProcessor = Depends(get_processor)
):
    """Lấy dữ liệu cho dashboard"""
    try:
        # Lấy dữ liệu đã xử lý
        if processor.processed_data is None:
            raise HTTPException(status_code=500, detail="Chưa có dữ liệu đã xử lý")
        
        df = processor.processed_data
        
        # Thống kê cơ bản
        total_fires = len(df)
        
        # Đảm bảo confidence_level là numeric
        df['confidence_level'] = pd.to_numeric(df['confidence_level'], errors='coerce')
        
        # Phân bố nguy cơ (giả định dựa trên confidence)
        risk_distribution = {
            "low": len(df[df['confidence_level'] < 0.3]),
            "medium": len(df[(df['confidence_level'] >= 0.3) & (df['confidence_level'] < 0.7)]),
            "high": len(df[(df['confidence_level'] >= 0.7) & (df['confidence_level'] < 0.9)]),
            "very_high": len(df[df['confidence_level'] >= 0.9])
        }
        
        high_risk_areas = risk_distribution["high"] + risk_distribution["very_high"]
        
        # Điểm cháy gần đây (7 ngày qua)
        recent_date = datetime.now() - timedelta(days=7)
        recent_fires = df[df['datetime'] >= recent_date].head(100)
        
        recent_fires_data = []
        for _, fire in recent_fires.iterrows():
            # Xác định mức độ nguy cơ
            if fire['confidence_level'] >= 0.9:
                risk_level = "Rất cao"
            elif fire['confidence_level'] >= 0.7:
                risk_level = "Cao"
            elif fire['confidence_level'] >= 0.3:
                risk_level = "Trung bình"
            else:
                risk_level = "Thấp"
            
            recent_fires_data.append(FireDataPoint(
                lat=fire.geometry.y,
                lon=fire.geometry.x,
                date=fire['datetime'].strftime('%Y-%m-%d'),
                confidence=float(fire['confidence_level']),
                frp=float(fire.get('fire_radiative_power', 0)),
                risk_level=risk_level
            ))
        
        # Dữ liệu bản đồ (grid)
        grid_data = processor.create_grid_features(grid_size=0.5)
        risk_map_data = []
        
        for _, grid in grid_data.iterrows():
            risk_map_data.append({
                "lat": grid['lat_center'],
                "lon": grid['lon_center'],
                "fire_count": int(grid['fire_count']),
                "risk_level": "Cao" if grid['fire_count'] > 5 else "Trung bình" if grid['fire_count'] > 2 else "Thấp"
            })
        
        return DashboardData(
            total_fires=total_fires,
            high_risk_areas=high_risk_areas,
            risk_distribution=risk_distribution,
            recent_fires=recent_fires_data,
            risk_map_data=risk_map_data
        )
        
    except Exception as e:
        logger.error(f"Lỗi khi lấy dữ liệu dashboard: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/fire-history")
async def get_fire_history(
    days: int = 30,
    processor: MODISProcessor = Depends(get_processor)
):
    """Lấy lịch sử cháy rừng"""
    try:
        if processor.processed_data is None:
            raise HTTPException(status_code=500, detail="Chưa có dữ liệu đã xử lý")
        
        # Lọc dữ liệu theo số ngày
        start_date = datetime.now() - timedelta(days=days)
        df = processor.processed_data[processor.processed_data['datetime'] >= start_date]
        
        # Nhóm theo ngày
        # Đảm bảo các cột numeric trước khi groupby
        df['confidence_level'] = pd.to_numeric(df['confidence_level'], errors='coerce')
        df['fire_radiative_power'] = pd.to_numeric(df['fire_radiative_power'], errors='coerce')
        
        daily_stats = df.groupby('date').agg({
            'geometry': 'count',
            'confidence_level': 'mean',
            'fire_radiative_power': 'mean'
        }).reset_index()
        
        daily_stats.columns = ['date', 'fire_count', 'avg_confidence', 'avg_frp']
        daily_stats['date'] = daily_stats['date'].dt.strftime('%Y-%m-%d')
        
        return daily_stats.to_dict('records')
        
    except Exception as e:
        logger.error(f"Lỗi khi lấy lịch sử cháy: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
