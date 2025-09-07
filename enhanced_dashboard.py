#!/usr/bin/env python3
"""
Dashboard nâng cao với tính toán nguy cơ cháy rừng
"""

import sys
import os
sys.path.append('src')

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
import uvicorn
import logging

# Import chỉ data processing, không import models
from data_processing.modis_processor import MODISProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Fire Risk Dashboard - Enhanced")

# Global processor
processor = None

def get_processor():
    global processor
    if processor is None:
        processor = MODISProcessor('data/', enhance_with_environmental=False)
        processor.load_modis_data()
        processor.preprocess_fire_data()
    return processor

def calculate_fire_risk_score(confidence, frp, brightness, scan, track):
    """
    Tính điểm nguy cơ cháy rừng dựa trên các yếu tố
    """
    # Normalize confidence (0-100 -> 0-1)
    conf_score = confidence / 100.0 if confidence > 0 else 0
    
    # Normalize FRP (0-1000 -> 0-1)
    frp_score = min(frp / 1000.0, 1.0) if frp > 0 else 0
    
    # Normalize brightness (300-500 -> 0-1)
    bright_score = min(max((brightness - 300) / 200.0, 0), 1) if brightness > 0 else 0
    
    # Scan và Track ảnh hưởng đến độ chính xác
    accuracy_factor = 1.0
    if scan > 1.0:
        accuracy_factor *= 0.9  # Scan cao = ít chính xác hơn
    if track > 1.0:
        accuracy_factor *= 0.9  # Track cao = ít chính xác hơn
    
    # Tính điểm nguy cơ tổng hợp
    risk_score = (conf_score * 0.4 + frp_score * 0.3 + bright_score * 0.3) * accuracy_factor
    
    return min(risk_score, 1.0)

def classify_risk_level(risk_score):
    """Phân loại mức độ nguy cơ"""
    if risk_score < 0.3:
        return "Thấp", "green"
    elif risk_score < 0.6:
        return "Trung bình", "yellow"
    elif risk_score < 0.8:
        return "Cao", "orange"
    else:
        return "Rất cao", "red"

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Dashboard chính"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>🔥 Fire Risk Dashboard - Enhanced</title>
        <meta charset="utf-8">
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.7.1/dist/leaflet.css" />
        <script src="https://unpkg.com/leaflet@1.7.1/dist/leaflet.js"></script>
        <style>
            body { margin: 0; padding: 0; font-family: Arial, sans-serif; background: #f5f5f5; }
            .container { display: flex; height: 100vh; }
            .sidebar { width: 350px; background: #2c3e50; color: white; padding: 20px; overflow-y: auto; }
            .main-content { flex: 1; padding: 20px; background: white; }
            .map-container { height: 80vh; border: 2px solid #34495e; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.1); }
            h1 { color: #e74c3c; margin-bottom: 20px; text-align: center; }
            h2 { color: #ecf0f1; margin-bottom: 15px; border-bottom: 2px solid #3498db; padding-bottom: 5px; }
            .stats { background: #34495e; padding: 15px; border-radius: 8px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.2); }
            .stat-item { margin-bottom: 10px; display: flex; justify-content: space-between; }
            .stat-label { font-weight: bold; color: #bdc3c7; }
            .stat-value { color: #e74c3c; font-size: 1.2em; font-weight: bold; }
            .risk-low { color: #27ae60; }
            .risk-medium { color: #f39c12; }
            .risk-high { color: #e67e22; }
            .risk-very-high { color: #e74c3c; }
            .loading { text-align: center; color: #7f8c8d; font-style: italic; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="sidebar">
                <h1>🔥 Fire Risk Dashboard</h1>
                <div class="stats">
                    <h2>📊 Thống kê Tổng quan</h2>
                    <div id="stats">
                        <div class="loading">Đang tải dữ liệu...</div>
                    </div>
                </div>
                <div class="stats">
                    <h2>⚠️ Phân bố Nguy cơ</h2>
                    <div id="risk-stats">
                        <div class="loading">Đang tính toán...</div>
                    </div>
                </div>
            </div>
            <div class="main-content">
                <h2>🗺️ Bản đồ Nguy cơ Cháy rừng</h2>
                <div id="map" class="map-container"></div>
            </div>
        </div>

        <script>
            // Khởi tạo bản đồ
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
                        <div class="stat-item">
                            <div class="stat-label">Tổng số điểm cháy:</div>
                            <div class="stat-value">${data.total_fires.toLocaleString()}</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Khu vực nguy cơ cao:</div>
                            <div class="stat-value risk-very-high">${data.high_risk_areas}</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Điểm cháy gần đây:</div>
                            <div class="stat-value">${data.recent_fires.length}</div>
                        </div>
                    `;
                    
                    // Update risk distribution
                    document.getElementById('risk-stats').innerHTML = `
                        <div class="stat-item">
                            <div class="stat-label risk-low">Thấp:</div>
                            <div class="stat-value risk-low">${data.risk_distribution.low}</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label risk-medium">Trung bình:</div>
                            <div class="stat-value risk-medium">${data.risk_distribution.medium}</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label risk-high">Cao:</div>
                            <div class="stat-value risk-high">${data.risk_distribution.high}</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label risk-very-high">Rất cao:</div>
                            <div class="stat-value risk-very-high">${data.risk_distribution.very_high}</div>
                        </div>
                    `;
                    
                    // Add fire points to map with risk-based coloring
                    data.recent_fires.forEach(fire => {
                        var color = fire.risk_color;
                        var riskLevel = fire.risk_level;
                        
                        var marker = L.circleMarker([fire.latitude, fire.longitude], {
                            radius: 6,
                            fillColor: color,
                            color: 'black',
                            weight: 1,
                            opacity: 1,
                            fillOpacity: 0.8
                        }).addTo(map);
                        
                        marker.bindPopup(`
                            <div style="font-family: Arial, sans-serif;">
                                <h3 style="color: ${color}; margin: 0 0 10px 0;">🔥 ${riskLevel}</h3>
                                <p><strong>Điểm cháy:</strong> ${fire.latitude.toFixed(4)}, ${fire.longitude.toFixed(4)}</p>
                                <p><strong>Nguy cơ:</strong> ${fire.risk_level} (${(fire.risk_score * 100).toFixed(1)}%)</p>
                                <p><strong>Confidence:</strong> ${(fire.confidence_level * 100).toFixed(1)}%</p>
                                <p><strong>FRP:</strong> ${fire.fire_radiative_power.toFixed(1)} MW</p>
                                <p><strong>Ngày:</strong> ${fire.date}</p>
                            </div>
                        `);
                    });
                    
                    // Add legend
                    var legend = L.control({position: 'bottomright'});
                    legend.onAdd = function (map) {
                        var div = L.DomUtil.create('div', 'info legend');
                        div.innerHTML = `
                            <div style="background: white; padding: 10px; border-radius: 5px; box-shadow: 0 2px 4px rgba(0,0,0,0.2);">
                                <h4 style="margin: 0 0 10px 0;">Mức độ Nguy cơ</h4>
                                <div style="display: flex; align-items: center; margin: 5px 0;"><div style="width: 12px; height: 12px; background: green; border-radius: 50%; margin-right: 8px;"></div>Thấp</div>
                                <div style="display: flex; align-items: center; margin: 5px 0;"><div style="width: 12px; height: 12px; background: yellow; border-radius: 50%; margin-right: 8px;"></div>Trung bình</div>
                                <div style="display: flex; align-items: center; margin: 5px 0;"><div style="width: 12px; height: 12px; background: orange; border-radius: 50%; margin-right: 8px;"></div>Cao</div>
                                <div style="display: flex; align-items: center; margin: 5px 0;"><div style="width: 12px; height: 12px; background: red; border-radius: 50%; margin-right: 8px;"></div>Rất cao</div>
                            </div>
                        `;
                        return div;
                    };
                    legend.addTo(map);
                })
                .catch(error => {
                    console.error('Error loading data:', error);
                    document.getElementById('stats').innerHTML = '<p style="color: #e74c3c;">Lỗi tải dữ liệu</p>';
                });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/api/health")
async def health_check():
    """Health check"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/api/dashboard-data")
async def get_dashboard_data():
    """Lấy dữ liệu cho dashboard với tính toán nguy cơ cháy rừng"""
    try:
        processor = get_processor()
        
        if processor.processed_data is None:
            raise HTTPException(status_code=500, detail="Chưa có dữ liệu đã xử lý")
        
        df = processor.processed_data
        
        # Đảm bảo các cột numeric
        df['CONFIDENCE'] = pd.to_numeric(df['CONFIDENCE'], errors='coerce')
        df['FRP'] = pd.to_numeric(df['FRP'], errors='coerce')
        df['BRIGHTNESS'] = pd.to_numeric(df['BRIGHTNESS'], errors='coerce')
        df['SCAN'] = pd.to_numeric(df['SCAN'], errors='coerce')
        df['TRACK'] = pd.to_numeric(df['TRACK'], errors='coerce')
        
        # Tính điểm nguy cơ cháy rừng
        df['risk_score'] = df.apply(lambda row: calculate_fire_risk_score(
            row['CONFIDENCE'], row['FRP'], row['BRIGHTNESS'], 
            row['SCAN'], row['TRACK']
        ), axis=1)
        
        # Phân loại mức độ nguy cơ
        risk_info = df.apply(lambda row: classify_risk_level(row['risk_score']), axis=1)
        df['risk_level'] = [info[0] for info in risk_info]
        df['risk_color'] = [info[1] for info in risk_info]
        
        # Thống kê cơ bản
        total_fires = len(df)
        
        # Phân bố nguy cơ dựa trên tính toán thực tế
        risk_distribution = {
            "low": len(df[df['risk_level'] == 'Thấp']),
            "medium": len(df[df['risk_level'] == 'Trung bình']),
            "high": len(df[df['risk_level'] == 'Cao']),
            "very_high": len(df[df['risk_level'] == 'Rất cao'])
        }
        
        high_risk_areas = risk_distribution["high"] + risk_distribution["very_high"]
        
        # Điểm cháy gần đây (7 ngày qua) với thông tin nguy cơ
        recent_date = datetime.now() - timedelta(days=7)
        recent_fires = df[df['datetime'] >= recent_date].head(200)  # Tăng số lượng để hiển thị
        
        recent_fires_data = []
        for _, fire in recent_fires.iterrows():
            recent_fires_data.append({
                "latitude": fire.geometry.y,
                "longitude": fire.geometry.x,
                "confidence_level": float(fire['CONFIDENCE']) / 100.0 if pd.notna(fire['CONFIDENCE']) else 0.0,
                "fire_radiative_power": float(fire['FRP']) if pd.notna(fire['FRP']) else 0.0,
                "risk_score": float(fire['risk_score']),
                "risk_level": fire['risk_level'],
                "risk_color": fire['risk_color'],
                "date": fire['datetime'].strftime('%Y-%m-%d') if pd.notna(fire['datetime']) else 'N/A'
            })
        
        return {
            "total_fires": total_fires,
            "high_risk_areas": high_risk_areas,
            "risk_distribution": risk_distribution,
            "recent_fires": recent_fires_data
        }
        
    except Exception as e:
        logger.error(f"Lỗi khi lấy dữ liệu dashboard: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    logger.info("Khởi động Enhanced Dashboard...")
    uvicorn.run(app, host="localhost", port=8000, log_level="info")
