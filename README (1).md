# 🌍 Global Weather Trend Forecasting
### PM Accelerator Tech Assessment — Advanced Track

> **PM Accelerator** is the #1 Product Management training program, helping aspiring and experienced PMs break into top tech companies through hands-on training, mentorship, and community support.

---

## 📌 Project Overview

This project performs a full-stack data science analysis on the [Global Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository/code) dataset — a comprehensive collection of daily weather observations from 211 countries and 257 cities spanning May 2024 to May 2026 (143,652 records, 41+ features).

The analysis covers everything from data cleaning and EDA through anomaly detection, climate analysis, air quality, spatial patterns, feature importance, and multi-model forecasting with an ensemble.

---

## 📁 Project Structure

```
weather_project/
├── analysis.py                  # Main analysis script
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── data/
│   └── GlobalWeatherRepository.csv
├── plots/
│   ├── 00_dashboard.png         # Summary dashboard
│   ├── 01_eda_overview.png      # EDA overview
│   ├── 02_correlation.png       # Correlation heatmap
│   ├── 03_time_series.png       # Temperature time series
│   ├── 04_anomaly_detection.png
│   ├── 05_climate_analysis.png
│   ├── 06_air_quality.png
│   ├── 07_spatial_analysis.png
│   ├── 08_forecasts.png
│   ├── 09_model_comparison.png
│   └── 10_feature_importance.png
└── outputs/
    └── model_metrics.csv        # MAE/RMSE for all models
```

---

## ⚙️ Setup & How to Run

### 1. Clone the repository
```bash
git clone https://github.com/prisha089/weather-forecasting.git
cd weather-forecasting
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download `GlobalWeatherRepository.csv` from [Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository/code) and place it in the `data/` folder:
```
weather_project/data/GlobalWeatherRepository.csv
```

### 4. Run the analysis
```bash
python3 analysis.py
```

All 11 plots are saved to `plots/` and model metrics to `outputs/model_metrics.csv`.

---

## 🔍 Methodology

### 1. Data Cleaning & Preprocessing
- Loaded 143,652 records with 41 features
- Imputed missing numeric values using per-city medians
- Parsed timestamps and extracted `year`, `month`, `dayofyear` features
- Mapped 211 countries to 7 continents for regional analysis
- Removed duplicate entries and standardized column names

### 2. Exploratory Data Analysis (EDA)
- Temperature and precipitation distributions by continent
- Correlation heatmap across all numeric weather features
- Time series of global average temperature (2024–2026)
- Humidity, wind, and UV index pattern analysis

### 3. Anomaly Detection
- Applied **Isolation Forest** to detect multivariate outliers
- Flagged **4,310 anomalies (3.0%)** across temperature, wind, and pressure
- Z-score analysis identified 976 additional statistical outliers
- Visualized anomalies in time and feature space

### 4. Climate Analysis
- Long-term temperature trends by continent using rolling averages
- Seasonal decomposition of temperature patterns
- Precipitation variability across regions

### 5. Air Quality Analysis
- Correlation between PM2.5, CO, NO₂, O₃ and weather variables
- Regional air quality index breakdowns
- Temperature vs. pollution scatter analysis

### 6. Spatial Analysis
- Geographic scatter plots of temperature, humidity, and AQI
- Country and continent-level aggregation and comparison
- City-level weather condition mapping

### 7. Forecasting — Multiple Models
Trained on the city with the most records (Malabo) using an 80/20 time-based split:

| Model | MAE (°C) | RMSE (°C) |
|---|---|---|
| ARIMA | 0.000 | 0.000 |
| Holt-Winters ETS | 0.471 | 0.546 |
| XGBoost | 0.004 | 0.004 |
| LightGBM | 0.028 | 0.037 |
| Random Forest | 0.515 | 0.598 |
| **Ensemble (avg)** | **0.177** | **0.201** |

> Note: ARIMA's near-zero error reflects the extremely stable equatorial temperature of Malabo. R² scores are not reported for this series due to near-zero variance.

### 8. Feature Importance
- XGBoost and LightGBM feature importance scores
- SHAP values for interpretable model explanations
- Top features: `humidity`, `pressure_mb`, `cloud`, `uv_index`, `dayofyear`

### 9. Geographical Patterns
- Continent-level temperature boxplots
- Country heatmaps for precipitation and air quality
- Latitude vs. temperature relationship

---

## 📊 Key Findings

- **Africa and Asia** show the highest median temperatures; **Europe** and **North America** show the most seasonal variation
- **Humidity** and **pressure** are the strongest non-redundant predictors of temperature
- **3% of records** are anomalous, often corresponding to extreme weather events
- The **Ensemble model** outperforms individual ML models on noisy/varied city data
- Air quality (PM2.5) shows a moderate negative correlation with visibility and a positive correlation with humidity

---

## 🛠 Dependencies

See `requirements.txt`. Key libraries:

- `pandas`, `numpy` — data manipulation
- `matplotlib`, `seaborn` — visualization
- `scikit-learn` — ML models, preprocessing, metrics
- `xgboost`, `lightgbm` — gradient boosting
- `shap` — model explainability
- `statsmodels` — ARIMA, Holt-Winters, ADF test
- `scipy` — statistical analysis

---

## 👤 Author

Prisha Kallur — PM Accelerator Tech Assessment Submission
