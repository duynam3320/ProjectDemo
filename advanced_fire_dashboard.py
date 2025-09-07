#!/usr/bin/env python3
"""
Dashboard nâng cao với dữ liệu môi trường và phân tích nguy cơ cháy rừng thực sự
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
from concurrent.futures import ThreadPoolExecutor
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Advanced Fire Risk Dashboard")

# Global data cache
fire_data = None
environmental_data = None
risk_analysis = None

class EnvironmentalDataFetcher:
    """Lấy dữ liệu môi trường thực tế"""
    
    def __init__(self):
        self.request_delay = 0.1
        self.last_request_time = 0
    
    def _rate_limit(self):
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.request_delay:
            time.sleep(self.request_delay - time_since_last)
        self.last_request_time = time.time()
    
    def get_weather_data(self, lat, lon, date=None):
        """Lấy dữ liệu thời tiết từ Open-Meteo"""
        try:
            self._rate_limit()
            
            if date is None:
                date = datetime.now().strftime('%Y-%m-%d')
            
            params = {
                'latitude': lat,
                'longitude': lon,
                'start_date': date,
                'end_date': (datetime.strptime(date, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d'),
                'hourly': ['temperature_2m', 'relative_humidity_2m', 'wind_speed_10m', 'precipitation'],
                'daily': ['temperature_2m_max', 'temperature_2m_min', 'precipitation_sum']
            }
            
            response = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if 'hourly' in data and 'daily' in data:
                return {
                    'temperature_avg': np.mean(data['hourly']['temperature_2m']),
                    'temperature_max': data['daily']['temperature_2m_max'][0],
                    'humidity_avg': np.mean(data['hourly']['relative_humidity_2m']),
                    'wind_speed_avg': np.mean(data['hourly']['wind_speed_10m']),
                    'precipitation': data['daily']['precipitation_sum'][0],
                    'date': date
                }
        except Exception as e:
            logger.warning(f"Lỗi lấy dữ liệu thời tiết cho {lat}, {lon}: {e}")
        
        # Dữ liệu mặc định
        return {
            'temperature_avg': 25.0,
            'temperature_max': 30.0,
            'humidity_avg': 60.0,
            'wind_speed_avg': 5.0,
            'precipitation': 0.0,
            'date': date
        }
    
    def get_elevation_data(self, lat, lon):
        """Lấy dữ liệu độ cao"""
        try:
            self._rate_limit()
            
            payload = {"locations": [{"latitude": lat, "longitude": lon}]}
            response = requests.post("https://api.open-elevation.com/api/v1/lookup", json=payload, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if 'results' in data and len(data['results']) > 0:
                return {'elevation': data['results'][0]['elevation']}
        except Exception as e:
            logger.warning(f"Lỗi lấy dữ liệu độ cao cho {lat}, {lon}: {e}")
        
        return {'elevation': 100.0}  # Mặc định

def calculate_fire_weather_index(temp, humidity, wind, precipitation):
    """Tính Fire Weather Index (FWI)"""
    # Nhiệt độ cao, độ ẩm thấp, gió mạnh, không mưa = nguy cơ cao
    temp_factor = np.clip((temp - 20) / 20, 0, 1)
    humidity_factor = np.clip((100 - humidity) / 100, 0, 1)
    wind_factor = np.clip(wind / 20, 0, 1)
    rain_factor = np.clip(1 - precipitation / 10, 0, 1)
    
    fwi = (temp_factor + humidity_factor + wind_factor + rain_factor) / 4
    return fwi

def calculate_drought_index(temp, humidity, precipitation, days_since_rain=0):
    """Tính chỉ số hạn hán"""
    temp_factor = np.clip((temp - 25) / 15, 0, 1)
    humidity_factor = np.clip((50 - humidity) / 50, 0, 1)
    rain_factor = np.clip(1 - precipitation / 5, 0, 1)
    drought_factor = np.clip(days_since_rain / 30, 0, 1)
    
    drought_index = (temp_factor + humidity_factor + rain_factor + drought_factor) / 4
    return drought_index

def calculate_vegetation_stress(temp, humidity, elevation):
    """Tính chỉ số stress thực vật"""
    temp_stress = np.clip((temp - 30) / 10, 0, 1)
    humidity_stress = np.clip((40 - humidity) / 40, 0, 1)
    elevation_stress = np.clip(elevation / 2000, 0, 1)
    
    vegetation_stress = (temp_stress + humidity_stress + elevation_stress) / 3
    return vegetation_stress

def calculate_comprehensive_fire_risk(fire_data, env_data):
    """Tính nguy cơ cháy rừng tổng hợp"""
    # Các yếu tố từ dữ liệu MODIS
    confidence = fire_data.get('CONFIDENCE', 0) / 100.0
    frp = min(fire_data.get('FRP', 0) / 1000.0, 1.0)
    brightness = min(max((fire_data.get('BRIGHTNESS', 300) - 300) / 200.0, 0), 1)
    
    # Các yếu tố môi trường
    temp = env_data.get('temperature_avg', 25)
    humidity = env_data.get('humidity_avg', 60)
    wind = env_data.get('wind_speed_avg', 5)
    precipitation = env_data.get('precipitation', 0)
    elevation = env_data.get('elevation', 100)
    
    # Tính các chỉ số
    fwi = calculate_fire_weather_index(temp, humidity, wind, precipitation)
    drought = calculate_drought_index(temp, humidity, precipitation)
    vegetation_stress = calculate_vegetation_stress(temp, humidity, elevation)
    
    # Tính nguy cơ tổng hợp
    fire_risk = (
        confidence * 0.2 +           # Mức độ tin cậy MODIS
        frp * 0.15 +                 # Năng lượng bức xạ
        brightness * 0.15 +          # Độ sáng nhiệt
        fwi * 0.25 +                 # Chỉ số thời tiết cháy
        drought * 0.15 +             # Chỉ số hạn hán
        vegetation_stress * 0.1      # Stress thực vật
    )
    
    return {
        'fire_risk': min(fire_risk, 1.0),
        'fwi': fwi,
        'drought_index': drought,
        'vegetation_stress': vegetation_stress,
        'temperature': temp,
        'humidity': humidity,
        'wind_speed': wind,
        'precipitation': precipitation,
        'elevation': elevation
    }

def load_and_enhance_data():
    """Load và tăng cường dữ liệu với thông tin môi trường"""
    global fire_data, environmental_data, risk_analysis
    
    logger.info("Đang load dữ liệu MODIS...")
    
    # Load dữ liệu MODIS
    import geopandas as gpd
    fire_data = gpd.read_file('data/fire_nrt_J2V-C2_648407.shp')
    
    # Chuyển đổi dữ liệu
    # Xử lý datetime an toàn
    fire_data['ACQ_TIME'] = fire_data['ACQ_TIME'].astype(str).str.zfill(4)
    fire_data['datetime'] = pd.to_datetime(fire_data['ACQ_DATE'].astype(str) + ' ' + fire_data['ACQ_TIME'], format='%Y-%m-%d %H%M', errors='coerce')
    fire_data['latitude'] = fire_data.geometry.y
    fire_data['longitude'] = fire_data.geometry.x
    
    logger.info(f"Đã load {len(fire_data)} điểm cháy")
    
    # Lấy sample để test (100 điểm đầu tiên)
    sample_data = fire_data.head(100)
    
    logger.info("Đang lấy dữ liệu môi trường...")
    
    # Lấy dữ liệu môi trường
    env_fetcher = EnvironmentalDataFetcher()
    environmental_data = []
    
    for idx, row in sample_data.iterrows():
        lat, lon = row['latitude'], row['longitude']
        date = row['datetime'].strftime('%Y-%m-%d')
        
        # Lấy dữ liệu thời tiết và độ cao
        weather = env_fetcher.get_weather_data(lat, lon, date)
        elevation = env_fetcher.get_elevation_data(lat, lon)
        
        env_data = {**weather, **elevation}
        environmental_data.append(env_data)
        
        if idx % 10 == 0:
            logger.info(f"Đã xử lý {idx + 1}/{len(sample_data)} điểm")
    
    logger.info("Đang tính toán nguy cơ cháy rừng...")
    
    # Tính toán nguy cơ
    risk_analysis = []
    for idx, (fire_row, env_row) in enumerate(zip(sample_data.iterrows(), environmental_data)):
        _, fire_data_row = fire_row
        risk_info = calculate_comprehensive_fire_risk(fire_data_row, env_row)
        
        # Phân loại nguy cơ
        risk_score = risk_info['fire_risk']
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
        
        risk_analysis.append({
            'latitude': fire_data_row['latitude'],
            'longitude': fire_data_row['longitude'],
            'date': fire_data_row['datetime'].strftime('%Y-%m-%d'),
            'confidence': fire_data_row['CONFIDENCE'],
            'frp': fire_data_row['FRP'],
            'brightness': fire_data_row['BRIGHTNESS'],
            'risk_score': risk_score,
            'risk_level': risk_level,
            'risk_color': risk_color,
            'fwi': risk_info['fwi'],
            'drought_index': risk_info['drought_index'],
            'vegetation_stress': risk_info['vegetation_stress'],
            'temperature': risk_info['temperature'],
            'humidity': risk_info['humidity'],
            'wind_speed': risk_info['wind_speed'],
            'precipitation': risk_info['precipitation'],
            'elevation': risk_info['elevation']
        })
    
    logger.info("Hoàn thành phân tích nguy cơ cháy rừng!")

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Dashboard chính với phân tích nâng cao"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>🔥 Advanced Fire Risk Dashboard</title>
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
                <h1>🔥 Advanced Fire Risk Dashboard</h1>
                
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
                                    <p style="margin: 2px 0;"><strong>Hạn hán:</strong> ${(fire.drought_index * 100).toFixed(1)}%</p>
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
    """Lấy dữ liệu dashboard với phân tích nâng cao"""
    global fire_data, risk_analysis
    
    if risk_analysis is None:
        raise HTTPException(status_code=500, detail="Dữ liệu chưa được load. Vui lòng chờ...")
    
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
    avg_drought = np.mean([r['drought_index'] for r in risk_data])
    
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
    logger.info("Khởi động Advanced Fire Risk Dashboard...")
    logger.info("Đang load và phân tích dữ liệu...")
    
    # Load dữ liệu trong background
    import threading
    def load_data():
        load_and_enhance_data()
    
    data_thread = threading.Thread(target=load_data)
    data_thread.daemon = True
    data_thread.start()
    
    uvicorn.run(app, host="localhost", port=8000, log_level="info")
