# 🔥 Hệ thống Dự đoán Nguy cơ Cháy rừng sử dụng LSTM

## 📋 Mô tả dự án
Hệ thống sử dụng mô hình Deep Learning LSTM để dự đoán các khu vực có nguy cơ cháy rừng cao dựa trên dữ liệu vệ tinh MODIS của NASA. Bao gồm dashboard theo dõi thời gian thực và ứng dụng thực tế.

## ✨ Tính năng chính
- 🔥 **Dự đoán nguy cơ cháy rừng** sử dụng mô hình LSTM
- 🗺️ **Dashboard tương tác** với bản đồ thời gian thực
- 📊 **Trực quan hóa dữ liệu** với biểu đồ và thống kê
- 🌡️ **Tích hợp dữ liệu thời tiết** và môi trường từ API
- 🏔️ **Dữ liệu địa hình** (độ cao, loại đất) từ OpenTopography
- 🌤️ **Dữ liệu khí tượng** (nhiệt độ, độ ẩm, gió, mưa) từ Open-Meteo
- 📱 **Giao diện web responsive** và thân thiện
- 🚨 **Cảnh báo tự động** khi phát hiện nguy cơ cao
- 📈 **Phân tích xu hướng** và dự báo dài hạn
- 🧠 **Features nâng cao** (FWI, Drought Index, Vegetation Stress)

## 🏗️ Cấu trúc dự án
```
D:\TLCN\Project\
├── 📁 data/                   # Dữ liệu MODIS (đã có sẵn)
│   ├── MODIS_C6_1_SouthEast_Asia_24h.shp
│   ├── MODIS_C6_1_SouthEast_Asia_24h.dbf
│   ├── MODIS_C6_1_SouthEast_Asia_24h.prj
│   └── MODIS_C6_1_SouthEast_Asia_24h.cpg
├── 📁 models/                 # Mô hình LSTM đã train
├── 📁 src/
│   ├── 📁 data_processing/    # Xử lý dữ liệu MODIS
│   │   └── modis_processor.py
│   ├── 📁 models/            # Định nghĩa mô hình LSTM
│   │   ├── lstm_fire_model.py
│   │   └── train_lstm.py
│   └── 📁 api/               # Backend API
│       └── main.py
├── 📁 notebooks/             # Jupyter notebooks cho analysis
├── 📁 tests/                 # Unit tests
├── 📁 docs/                  # Documentation
├── 📁 logs/                  # Log files
├── 📁 outputs/               # Output files
├── 📄 requirements.txt       # Dependencies
├── 📄 config.py             # Cấu hình hệ thống
├── 📄 run_system.py         # Script chính
└── 📄 README.md             # Hướng dẫn này
```

## 🚀 Cài đặt nhanh

### 1. Cài đặt dependencies
```bash
# Tạo virtual environment
python -m venv venv
venv\Scripts\activate     # Windows

# Cài đặt packages
pip install -r requirements.txt
```

### 2. Dữ liệu đã sẵn sàng
Dữ liệu MODIS đã được copy từ `D:\TLCN\MODIS_C6_1_SouthEast_Asia_24h` vào thư mục `data/`

### 3. Cấu hình API Keys (Tùy chọn)
```bash
# Copy file cấu hình
copy env_example.txt .env

# Chỉnh sửa .env với API keys thực tế
# OpenWeatherMap: https://openweathermap.org/api (miễn phí)
# OpenTopography: https://opentopography.org/ (miễn phí)
```

## 🎯 Sử dụng

### Chạy toàn bộ hệ thống
```bash
python run_system.py --mode full
```

### Chỉ huấn luyện mô hình
```bash
python run_system.py --mode train
```

### Chỉ chạy dashboard
```bash
python run_system.py --mode dashboard
```

### Truy cập dashboard
Mở trình duyệt và truy cập: `http://localhost:8000`

## 📊 Dữ liệu MODIS

### Dữ liệu hiện có
- **MODIS Fire Hotspots**: Dữ liệu điểm cháy từ vệ tinh
- **Format**: ESRI Shapefile (.shp, .dbf, .prj, .cpg)
- **Nguồn**: [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/)
- **Khu vực**: Đông Nam Á
- **Thời gian**: 24 giờ

### Cấu trúc dữ liệu
- **ACQ_DATE**: Ngày phát hiện
- **ACQ_TIME**: Thời gian phát hiện
- **CONFIDENCE**: Mức độ tin cậy
- **FRP**: Fire Radiative Power (MW)
- **geometry**: Tọa độ địa lý

## 🔧 Cấu hình

Chỉnh sửa file `config.py` để tùy chỉnh:
- Đường dẫn dữ liệu
- Tham số mô hình LSTM
- Cấu hình API và dashboard
- Mức độ nguy cơ

## 📈 API Endpoints

### Dự đoán nguy cơ
```bash
POST /api/predict
{
    "lat": 10.8231,
    "lon": 106.6297,
    "date": "2024-01-15",
    "features": {...}
}
```

### Lấy dữ liệu dashboard
```bash
GET /api/dashboard-data
```

### Lịch sử cháy rừng
```bash
GET /api/fire-history?days=30
```

## 🧪 Phát triển

### Chạy notebook phân tích
```bash
jupyter notebook notebooks/fire_risk_analysis.ipynb
```

### Test hệ thống
```bash
python demo.py
```

### Test tích hợp dữ liệu môi trường
```bash
python test_environmental_integration.py
```

## 📝 Ví dụ sử dụng

### 1. Phân tích dữ liệu với thông tin môi trường
```python
from src.data_processing.modis_processor import MODISProcessor

# Khởi tạo với tăng cường dữ liệu môi trường
processor = MODISProcessor("data/", enhance_with_environmental=True)
fire_data = processor.load_modis_data()
processed_data = processor.preprocess_fire_data()

# Tăng cường với dữ liệu môi trường
enhanced_data = processor.enhance_with_environmental_data(sample_size=100)
print(f"Features có sẵn: {processor.get_enhanced_features()}")
```

### 2. Huấn luyện mô hình
```python
from src.models.lstm_fire_model import LSTMFirePredictor

predictor = LSTMFirePredictor()
model = predictor.build_model()
# ... training code
```

### 3. Dự đoán nguy cơ
```python
risk_level = predictor.predict_risk_level(input_data)
print(f"Nguy cơ: {risk_level}")
```

## 🎯 Các bước thực hiện

1. **Cài đặt dependencies**: `pip install -r requirements.txt`
2. **Test tích hợp dữ liệu môi trường**: `python test_environmental_integration.py`
3. **Huấn luyện mô hình**: `python run_system.py --mode train`
4. **Chạy dashboard**: `python run_system.py --mode dashboard`
5. **Truy cập**: `http://localhost:8000`

## 🌍 Dữ liệu Môi trường

### APIs được sử dụng:
- **Open-Meteo**: Dữ liệu thời tiết miễn phí (nhiệt độ, độ ẩm, gió, mưa)
- **Open-Elevation**: Dữ liệu độ cao miễn phí
- **OpenLandMap**: Dữ liệu loại đất miễn phí
- **OpenWeatherMap**: API thời tiết bổ sung (cần API key)

### Features môi trường:
- **FWI (Fire Weather Index)**: Chỉ số thời tiết cháy rừng
- **Drought Index**: Chỉ số hạn hán
- **Vegetation Stress**: Chỉ số stress thực vật
- **Topographic Risk**: Nguy cơ cháy theo địa hình
- **Land Cover Susceptibility**: Khả năng cháy theo loại đất
- **Combined Fire Risk**: Điểm nguy cơ tổng hợp

## 📞 Liên hệ

- **Email**: contact@firerisk.com
- **GitHub**: [@your-username](https://github.com/your-username)
- **Project Link**: [https://github.com/your-repo/fire-risk-prediction](https://github.com/your-repo/fire-risk-prediction)

## 🙏 Acknowledgments

- [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) - Dữ liệu MODIS
- [TensorFlow](https://tensorflow.org/) - Deep Learning framework
- [FastAPI](https://fastapi.tiangolo.com/) - Web framework
- [Folium](https://python-visualization.github.io/folium/) - Bản đồ tương tác
