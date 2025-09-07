#!/usr/bin/env python3
"""
Dashboard đơn giản không cần TensorFlow
"""

import sys
import os
sys.path.append('src')

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import logging

# Import chỉ data processing, không import models
from data_processing.modis_processor import MODISProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Fire Risk Dashboard - Simple")

# Global processor
processor = None

def get_processor():
    global processor
    if processor is None:
        processor = MODISProcessor('data/', enhance_with_environmental=False)
        processor.load_modis_data()
        processor.preprocess_fire_data()
    return processor

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Dashboard chính"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>🔥 Fire Risk Dashboard</title>
        <meta charset="utf-8">
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.7.1/dist/leaflet.css" />
        <script src="https://unpkg.com/leaflet@1.7.1/dist/leaflet.js"></script>
        <style>
            body { margin: 0; padding: 0; font-family: Arial, sans-serif; }
            .container { display: flex; height: 100vh; }
            .sidebar { width: 300px; background: #f5f5f5; padding: 20px; overflow-y: auto; }
            .main-content { flex: 1; padding: 20px; }
            .map-container { height: 80vh; border: 1px solid #ddd; border-radius: 8px; }
            h1 { color: #d32f2f; margin-bottom: 20px; }
            h2 { color: #333; margin-bottom: 15px; }
            .stats { background: white; padding: 15px; border-radius: 8px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
            .stat-item { margin-bottom: 10px; }
            .stat-label { font-weight: bold; color: #666; }
            .stat-value { color: #d32f2f; font-size: 1.2em; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="sidebar">
                <h1>🔥 Fire Risk Dashboard</h1>
                <div class="stats">
                    <h2>Thống kê</h2>
                    <div id="stats">
                        <p>Đang tải dữ liệu...</p>
                    </div>
                </div>
            </div>
            <div class="main-content">
                <h2>Bản đồ Nguy cơ Cháy rừng</h2>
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
                            <div class="stat-value">${data.total_fires}</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Khu vực nguy cơ cao:</div>
                            <div class="stat-value">${data.high_risk_areas}</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Phân bố nguy cơ:</div>
                            <div class="stat-value">
                                <div>Thấp: ${data.risk_distribution.low}</div>
                                <div>Trung bình: ${data.risk_distribution.medium}</div>
                                <div>Cao: ${data.risk_distribution.high}</div>
                                <div>Rất cao: ${data.risk_distribution.very_high}</div>
                            </div>
                        </div>
                    `;
                    
                    // Add fire points to map
                    data.recent_fires.forEach(fire => {
                        var color = 'red';
                        if (fire.confidence_level < 0.3) color = 'green';
                        else if (fire.confidence_level < 0.7) color = 'orange';
                        else if (fire.confidence_level < 0.9) color = 'red';
                        else color = 'darkred';
                        
                        L.circleMarker([fire.latitude, fire.longitude], {
                            radius: 5,
                            fillColor: color,
                            color: 'black',
                            weight: 1,
                            opacity: 1,
                            fillOpacity: 0.8
                        }).addTo(map).bindPopup(`
                            <b>Điểm cháy</b><br>
                            Confidence: ${fire.confidence_level}<br>
                            FRP: ${fire.fire_radiative_power}<br>
                            Ngày: ${fire.date}
                        `);
                    });
                })
                .catch(error => {
                    console.error('Error loading data:', error);
                    document.getElementById('stats').innerHTML = '<p style="color: red;">Lỗi tải dữ liệu</p>';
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
    """Lấy dữ liệu cho dashboard"""
    try:
        processor = get_processor()
        
        if processor.processed_data is None:
            raise HTTPException(status_code=500, detail="Chưa có dữ liệu đã xử lý")
        
        df = processor.processed_data
        
        # Đảm bảo confidence_level là numeric
        df['confidence_level'] = pd.to_numeric(df['confidence_level'], errors='coerce')
        
        # Thống kê cơ bản
        total_fires = len(df)
        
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
            recent_fires_data.append({
                "latitude": fire['latitude'],
                "longitude": fire['longitude'],
                "confidence_level": float(fire['confidence_level']) if pd.notna(fire['confidence_level']) else 0.0,
                "fire_radiative_power": float(fire['fire_radiative_power']) if pd.notna(fire['fire_radiative_power']) else 0.0,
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
    logger.info("Khởi động Simple Dashboard...")
    uvicorn.run(app, host="localhost", port=8000, log_level="info")
