#!/usr/bin/env python3
"""
Dashboard đơn giản với dữ liệu môi trường và phân tích nguy cơ cháy rừng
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
import requests
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Simple Fire Risk Dashboard")

# Global data cache
fire_data = None
risk_analysis = None

def load_fire_data():
    """Load dữ liệu MODIS"""
    global fire_data
    
    logger.info("Đang load dữ liệu MODIS...")
    
    import geopandas as gpd
    fire_data = gpd.read_file('data/fire_nrt_J2V-C2_648407.shp')
    
    # Xử lý datetime an toàn
    fire_data['ACQ_TIME'] = fire_data['ACQ_TIME'].astype(str).str.zfill(4)
    fire_data['datetime'] = pd.to_datetime(
        fire_data['ACQ_DATE'].astype(str) + ' ' + fire_data['ACQ_TIME'], 
        format='%Y-%m-%d %H%M', 
        errors='coerce'
    )
    fire_data['latitude'] = fire_data.geometry.y
    fire_data['longitude'] = fire_data.geometry.x
    
    # Loại bỏ các dòng có datetime không hợp lệ
    fire_data = fire_data.dropna(subset=['datetime'])
    
    logger.info(f"Đã load {len(fire_data)} điểm cháy")
    return fire_data

def get_weather_data(lat, lon):
    """Lấy dữ liệu thời tiết đơn giản"""
    try:
        # Sử dụng dữ liệu mẫu thay vì API thực
        # Trong thực tế, bạn có thể gọi API thời tiết
        np.random.seed(int(lat * 1000 + lon))  # Seed dựa trên tọa độ
        
        return {
            'temperature': np.random.uniform(20, 35),
            'humidity': np.random.uniform(30, 80),
            'wind_speed': np.random.uniform(0, 15),
            'precipitation': np.random.exponential(2),
            'elevation': np.random.uniform(0, 2000)
        }
    except Exception as e:
        logger.warning(f"Lỗi lấy dữ liệu thời tiết: {e}")
        return {
            'temperature': 25.0,
            'humidity': 60.0,
            'wind_speed': 5.0,
            'precipitation': 0.0,
            'elevation': 100.0
        }

def calculate_fire_risk(fire_row, weather_data):
    """Tính nguy cơ cháy rừng"""
    # Dữ liệu MODIS - xử lý an toàn kiểu dữ liệu
    try:
        confidence = float(fire_row['CONFIDENCE']) / 100.0 if pd.notna(fire_row['CONFIDENCE']) else 0.5
    except (ValueError, TypeError):
        confidence = 0.5
    
    try:
        frp = min(float(fire_row['FRP']) / 1000.0, 1.0) if pd.notna(fire_row['FRP']) else 0.0
    except (ValueError, TypeError):
        frp = 0.0
    
    try:
        brightness = min(max((float(fire_row['BRIGHTNESS']) - 300) / 200.0, 0), 1) if pd.notna(fire_row['BRIGHTNESS']) else 0.5
    except (ValueError, TypeError):
        brightness = 0.5
    
    # Dữ liệu môi trường
    temp = weather_data['temperature']
    humidity = weather_data['humidity']
    wind = weather_data['wind_speed']
    precipitation = weather_data['precipitation']
    elevation = weather_data['elevation']
    
    # Tính các chỉ số
    # Fire Weather Index
    temp_factor = np.clip((temp - 20) / 20, 0, 1)
    humidity_factor = np.clip((100 - humidity) / 100, 0, 1)
    wind_factor = np.clip(wind / 20, 0, 1)
    rain_factor = np.clip(1 - precipitation / 10, 0, 1)
    fwi = (temp_factor + humidity_factor + wind_factor + rain_factor) / 4
    
    # Drought Index
    drought = np.clip((temp - 25) / 15 + (50 - humidity) / 50 + (1 - precipitation / 5), 0, 1) / 3
    
    # Vegetation Stress
    vegetation_stress = np.clip((temp - 30) / 10 + (40 - humidity) / 40 + elevation / 2000, 0, 1) / 3
    
    # Tính nguy cơ tổng hợp
    risk_score = (
        confidence * 0.2 +           # Mức độ tin cậy MODIS
        frp * 0.15 +                 # Năng lượng bức xạ
        brightness * 0.15 +          # Độ sáng nhiệt
        fwi * 0.25 +                 # Chỉ số thời tiết cháy
        drought * 0.15 +             # Chỉ số hạn hán
        vegetation_stress * 0.1      # Stress thực vật
    )
    
    # Phân loại nguy cơ
    if risk_score < 0.3:
        risk_level = "Thấp"
        risk_color = "green"
    elif risk_score < 0.6:
        risk_level = "Trung bình"
        risk_color = "yellow"
    elif risk_score < 0.8:
        risk_level = "Cao"
        risk_color = "orange"
    else:
        risk_level = "Rất cao"
        risk_color = "red"
    
    return {
        'risk_score': min(risk_score, 1.0),
        'risk_level': risk_level,
        'risk_color': risk_color,
        'fwi': fwi,
        'drought': drought,
        'vegetation_stress': vegetation_stress,
        'temperature': temp,
        'humidity': humidity,
        'wind_speed': wind,
        'precipitation': precipitation,
        'elevation': elevation
    }

def analyze_fire_risks():
    """Phân tích nguy cơ cháy rừng"""
    global fire_data, risk_analysis
    
    if fire_data is None:
        fire_data = load_fire_data()
    
    logger.info("Đang phân tích nguy cơ cháy rừng...")
    
    # Lấy sample 200 điểm để test
    sample_data = fire_data.head(200)
    risk_analysis = []
    
    for idx, (_, row) in enumerate(sample_data.iterrows()):
        # Lấy dữ liệu thời tiết
        weather = get_weather_data(row['latitude'], row['longitude'])
        
        # Tính nguy cơ
        risk_info = calculate_fire_risk(row, weather)
        
        # Xử lý dữ liệu hiển thị an toàn
        try:
            confidence_display = float(row['CONFIDENCE']) if pd.notna(row['CONFIDENCE']) else 0
        except (ValueError, TypeError):
            confidence_display = 0
            
        try:
            frp_display = float(row['FRP']) if pd.notna(row['FRP']) else 0
        except (ValueError, TypeError):
            frp_display = 0
            
        try:
            brightness_display = float(row['BRIGHTNESS']) if pd.notna(row['BRIGHTNESS']) else 0
        except (ValueError, TypeError):
            brightness_display = 0
        
        risk_analysis.append({
            'latitude': row['latitude'],
            'longitude': row['longitude'],
            'date': row['datetime'].strftime('%Y-%m-%d') if pd.notna(row['datetime']) else 'N/A',
            'confidence': confidence_display,
            'frp': frp_display,
            'brightness': brightness_display,
            **risk_info
        })
        
        if (idx + 1) % 50 == 0:
            logger.info(f"Đã phân tích {idx + 1}/{len(sample_data)} điểm")
    
    logger.info("Hoàn thành phân tích nguy cơ cháy rừng!")

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Dashboard chính"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>🔥 Simple Fire Risk Dashboard</title>
        <meta charset="utf-8">
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.7.1/dist/leaflet.css" />
        <script src="https://unpkg.com/leaflet@1.7.1/dist/leaflet.js"></script>
        <style>
            body { margin: 0; padding: 0; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #f8f9fa; }
            .container { display: flex; height: 100vh; }
            .sidebar { width: 400px; background: linear-gradient(135deg, #2c3e50, #34495e); color: white; padding: 20px; overflow-y: auto; }
            .main-content { flex: 1; padding: 20px; background: white; }
            .map-container { height: 85vh; border: 3px solid #3498db; border-radius: 12px; box-shadow: 0 8px 16px rgba(0,0,0,0.1); }
            h1 { color: #e74c3c; margin-bottom: 20px; text-align: center; font-size: 1.8em; }
            h2 { color: #ecf0f1; margin-bottom: 15px; border-bottom: 3px solid #3498db; padding-bottom: 8px; }
            .stats { background: rgba(52, 73, 94, 0.8); padding: 20px; border-radius: 12px; margin-bottom: 20px; box-shadow: 0 4px 8px rgba(0,0,0,0.2); }
            .stat-item { margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center; }
            .stat-label { font-weight: bold; color: #bdc3c7; font-size: 0.95em; }
            .stat-value { color: #e74c3c; font-size: 1.3em; font-weight: bold; }
            .risk-low { color: #27ae60; }
            .risk-medium { color: #f39c12; }
            .risk-high { color: #e67e22; }
            .risk-very-high { color: #e74c3c; }
            .loading { text-align: center; color: #7f8c8d; font-style: italic; padding: 20px; }
            .insight-box { background: rgba(52, 152, 219, 0.1); border-left: 4px solid #3498db; padding: 15px; margin: 10px 0; border-radius: 8px; }
            .insight-title { color: #3498db; font-weight: bold; margin-bottom: 8px; }
            .insight-text { color: #ecf0f1; font-size: 0.9em; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="sidebar">
                <h1>🔥 Simple Fire Risk Dashboard</h1>
                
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
                
                <div class="stats">
                    <h2>🌡️ Dữ liệu Môi trường</h2>
                    <div id="env-stats">
                        <div class="loading">Đang phân tích...</div>
                    </div>
                </div>
                
                <div class="insight-box">
                    <div class="insight-title">💡 Insight</div>
                    <div class="insight-text" id="insights">
                        Đang phân tích dữ liệu để đưa ra insights...
                    </div>
                </div>
            </div>
            
            <div class="main-content">
                <h2>🗺️ Bản đồ Nguy cơ Cháy rừng với Dữ liệu Môi trường</h2>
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
                            <div class="stat-label">Điểm đã phân tích:</div>
                            <div class="stat-value">${data.analyzed_fires}</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Khu vực nguy cơ cao:</div>
                            <div class="stat-value risk-very-high">${data.high_risk_areas}</div>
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
                    
                    // Update environmental stats
                    document.getElementById('env-stats').innerHTML = `
                        <div class="stat-item">
                            <div class="stat-label">Nhiệt độ TB:</div>
                            <div class="stat-value">${data.env_stats.avg_temp.toFixed(1)}°C</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Độ ẩm TB:</div>
                            <div class="stat-value">${data.env_stats.avg_humidity.toFixed(1)}%</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Gió TB:</div>
                            <div class="stat-value">${data.env_stats.avg_wind.toFixed(1)} m/s</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-label">Mưa TB:</div>
                            <div class="stat-value">${data.env_stats.avg_precipitation.toFixed(1)} mm</div>
                        </div>
                    `;
                    
                    // Update insights
                    document.getElementById('insights').innerHTML = data.insights;
                    
                    // Add fire points to map
                    data.fire_points.forEach(fire => {
                        var marker = L.circleMarker([fire.latitude, fire.longitude], {
                            radius: 8,
                            fillColor: fire.risk_color,
                            color: 'black',
                            weight: 2,
                            opacity: 1,
                            fillOpacity: 0.8
                        }).addTo(map);
                        
                        marker.bindPopup(`
                            <div style="font-family: 'Segoe UI', sans-serif; min-width: 300px;">
                                <h3 style="color: ${fire.risk_color}; margin: 0 0 15px 0; text-align: center;">🔥 ${fire.risk_level}</h3>
                                
                                <div style="background: #f8f9fa; padding: 10px; border-radius: 8px; margin-bottom: 10px;">
                                    <h4 style="margin: 0 0 8px 0; color: #2c3e50;">📍 Thông tin Vị trí</h4>
                                    <p style="margin: 2px 0;"><strong>Tọa độ:</strong> ${fire.latitude.toFixed(4)}, ${fire.longitude.toFixed(4)}</p>
                                    <p style="margin: 2px 0;"><strong>Ngày:</strong> ${fire.date}</p>
                                </div>
                                
                                <div style="background: #fff3cd; padding: 10px; border-radius: 8px; margin-bottom: 10px;">
                                    <h4 style="margin: 0 0 8px 0; color: #856404;">⚠️ Phân tích Nguy cơ</h4>
                                    <p style="margin: 2px 0;"><strong>Điểm nguy cơ:</strong> ${(fire.risk_score * 100).toFixed(1)}%</p>
                                    <p style="margin: 2px 0;"><strong>FWI:</strong> ${(fire.fwi * 100).toFixed(1)}%</p>
                                    <p style="margin: 2px 0;"><strong>Hạn hán:</strong> ${(fire.drought * 100).toFixed(1)}%</p>
                                    <p style="margin: 2px 0;"><strong>Stress TV:</strong> ${(fire.vegetation_stress * 100).toFixed(1)}%</p>
                                </div>
                                
                                <div style="background: #d1ecf1; padding: 10px; border-radius: 8px; margin-bottom: 10px;">
                                    <h4 style="margin: 0 0 8px 0; color: #0c5460;">🌡️ Điều kiện Môi trường</h4>
                                    <p style="margin: 2px 0;"><strong>Nhiệt độ:</strong> ${fire.temperature.toFixed(1)}°C</p>
                                    <p style="margin: 2px 0;"><strong>Độ ẩm:</strong> ${fire.humidity.toFixed(1)}%</p>
                                    <p style="margin: 2px 0;"><strong>Gió:</strong> ${fire.wind_speed.toFixed(1)} m/s</p>
                                    <p style="margin: 2px 0;"><strong>Mưa:</strong> ${fire.precipitation.toFixed(1)} mm</p>
                                    <p style="margin: 2px 0;"><strong>Độ cao:</strong> ${fire.elevation.toFixed(0)} m</p>
                                </div>
                                
                                <div style="background: #f8d7da; padding: 10px; border-radius: 8px;">
                                    <h4 style="margin: 0 0 8px 0; color: #721c24;">🔥 Dữ liệu MODIS</h4>
                                    <p style="margin: 2px 0;"><strong>Confidence:</strong> ${fire.confidence}%</p>
                                    <p style="margin: 2px 0;"><strong>FRP:</strong> ${fire.frp.toFixed(1)} MW</p>
                                    <p style="margin: 2px 0;"><strong>Brightness:</strong> ${fire.brightness.toFixed(1)}K</p>
                                </div>
                            </div>
                        `);
                    });
                    
                    // Add legend
                    var legend = L.control({position: 'bottomright'});
                    legend.onAdd = function (map) {
                        var div = L.DomUtil.create('div', 'info legend');
                        div.innerHTML = `
                            <div style="background: white; padding: 15px; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.2); font-family: 'Segoe UI', sans-serif;">
                                <h4 style="margin: 0 0 12px 0; color: #2c3e50;">🎯 Mức độ Nguy cơ</h4>
                                <div style="display: flex; align-items: center; margin: 8px 0;"><div style="width: 16px; height: 16px; background: green; border-radius: 50%; margin-right: 10px; border: 2px solid #000;"></div><strong>Thấp</strong> (< 30%)</div>
                                <div style="display: flex; align-items: center; margin: 8px 0;"><div style="width: 16px; height: 16px; background: yellow; border-radius: 50%; margin-right: 10px; border: 2px solid #000;"></div><strong>Trung bình</strong> (30-60%)</div>
                                <div style="display: flex; align-items: center; margin: 8px 0;"><div style="width: 16px; height: 16px; background: orange; border-radius: 50%; margin-right: 10px; border: 2px solid #000;"></div><strong>Cao</strong> (60-80%)</div>
                                <div style="display: flex; align-items: center; margin: 8px 0;"><div style="width: 16px; height: 16px; background: red; border-radius: 50%; margin-right: 10px; border: 2px solid #000;"></div><strong>Rất cao</strong> (> 80%)</div>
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
    """Lấy dữ liệu dashboard"""
    global fire_data, risk_analysis
    
    if risk_analysis is None:
        # Load dữ liệu nếu chưa có
        analyze_fire_risks()
    
    if risk_analysis is None:
        raise HTTPException(status_code=500, detail="Không thể load dữ liệu")
    
    # Thống kê cơ bản
    total_fires = len(fire_data) if fire_data is not None else 0
    analyzed_fires = len(risk_analysis)
    
    # Phân bố nguy cơ
    risk_distribution = {
        "low": len([r for r in risk_analysis if r['risk_level'] == 'Thấp']),
        "medium": len([r for r in risk_analysis if r['risk_level'] == 'Trung bình']),
        "high": len([r for r in risk_analysis if r['risk_level'] == 'Cao']),
        "very_high": len([r for r in risk_analysis if r['risk_level'] == 'Rất cao'])
    }
    
    high_risk_areas = risk_distribution["high"] + risk_distribution["very_high"]
    
    # Thống kê môi trường
    env_stats = {
        "avg_temp": np.mean([r['temperature'] for r in risk_analysis]),
        "avg_humidity": np.mean([r['humidity'] for r in risk_analysis]),
        "avg_wind": np.mean([r['wind_speed'] for r in risk_analysis]),
        "avg_precipitation": np.mean([r['precipitation'] for r in risk_analysis])
    }
    
    # Tạo insights
    insights = generate_insights(risk_analysis, env_stats)
    
    return {
        "total_fires": total_fires,
        "analyzed_fires": analyzed_fires,
        "high_risk_areas": high_risk_areas,
        "risk_distribution": risk_distribution,
        "env_stats": env_stats,
        "fire_points": risk_analysis,
        "insights": insights
    }

def generate_insights(risk_data, env_stats):
    """Tạo insights từ dữ liệu phân tích"""
    high_risk_count = len([r for r in risk_data if r['risk_level'] in ['Cao', 'Rất cao']])
    total_count = len(risk_data)
    high_risk_percentage = (high_risk_count / total_count * 100) if total_count > 0 else 0
    
    avg_risk = np.mean([r['risk_score'] for r in risk_data])
    avg_fwi = np.mean([r['fwi'] for r in risk_data])
    avg_drought = np.mean([r['drought'] for r in risk_data])
    
    insights = []
    
    if high_risk_percentage > 20:
        insights.append(f"⚠️ <strong>Cảnh báo:</strong> {high_risk_percentage:.1f}% điểm cháy có nguy cơ cao!")
    elif high_risk_percentage > 10:
        insights.append(f"🔶 <strong>Chú ý:</strong> {high_risk_percentage:.1f}% điểm cháy có nguy cơ trung bình-cao.")
    else:
        insights.append(f"✅ <strong>Tốt:</strong> Chỉ {high_risk_percentage:.1f}% điểm cháy có nguy cơ cao.")
    
    if avg_fwi > 0.7:
        insights.append(f"🌡️ <strong>Thời tiết:</strong> Điều kiện thời tiết rất thuận lợi cho cháy rừng (FWI: {avg_fwi:.2f})")
    elif avg_fwi > 0.5:
        insights.append(f"🌡️ <strong>Thời tiết:</strong> Điều kiện thời tiết có nguy cơ cháy rừng (FWI: {avg_fwi:.2f})")
    else:
        insights.append(f"🌡️ <strong>Thời tiết:</strong> Điều kiện thời tiết ít nguy cơ cháy rừng (FWI: {avg_fwi:.2f})")
    
    if avg_drought > 0.7:
        insights.append(f"🏜️ <strong>Hạn hán:</strong> Tình trạng hạn hán nghiêm trọng (Chỉ số: {avg_drought:.2f})")
    elif avg_drought > 0.5:
        insights.append(f"🏜️ <strong>Hạn hán:</strong> Có dấu hiệu hạn hán (Chỉ số: {avg_drought:.2f})")
    else:
        insights.append(f"💧 <strong>Hạn hán:</strong> Tình trạng ẩm ướt bình thường (Chỉ số: {avg_drought:.2f})")
    
    if env_stats['avg_temp'] > 35:
        insights.append(f"🌡️ <strong>Nhiệt độ:</strong> Nhiệt độ rất cao ({env_stats['avg_temp']:.1f}°C) - tăng nguy cơ cháy")
    elif env_stats['avg_temp'] > 30:
        insights.append(f"🌡️ <strong>Nhiệt độ:</strong> Nhiệt độ cao ({env_stats['avg_temp']:.1f}°C)")
    else:
        insights.append(f"🌡️ <strong>Nhiệt độ:</strong> Nhiệt độ bình thường ({env_stats['avg_temp']:.1f}°C)")
    
    if env_stats['avg_humidity'] < 40:
        insights.append(f"💨 <strong>Độ ẩm:</strong> Độ ẩm thấp ({env_stats['avg_humidity']:.1f}%) - khô ráo, dễ cháy")
    elif env_stats['avg_humidity'] < 60:
        insights.append(f"💨 <strong>Độ ẩm:</strong> Độ ẩm trung bình ({env_stats['avg_humidity']:.1f}%)")
    else:
        insights.append(f"💨 <strong>Độ ẩm:</strong> Độ ẩm cao ({env_stats['avg_humidity']:.1f}%) - ẩm ướt, ít nguy cơ")
    
    return "<br>".join(insights)

if __name__ == "__main__":
    logger.info("Khởi động Simple Fire Risk Dashboard...")
    uvicorn.run(app, host="localhost", port=8000, log_level="info")
