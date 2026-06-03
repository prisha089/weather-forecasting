"""
Weather Trend Forecasting - Advanced Assessment
Global Weather Repository Analysis
PM Accelerator Tech Assessment
"""

PM_ACCELERATOR_MISSION = """
PM Accelerator is the #1 Product Management training program
that helps aspiring and experienced PMs break into top tech
companies. We provide hands-on training, mentorship, and
community support to accelerate your PM career journey.
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import shap
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import adfuller
from sklearn.ensemble import IsolationForest

BASE = os.path.dirname(os.path.abspath(__file__))
DATA  = os.path.join(BASE, 'data')
OUT   = os.path.join(BASE, 'plots')
OUTF  = os.path.join(BASE, 'outputs')
for d in [OUT, OUTF]:
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({
    'figure.facecolor': '#0f1117', 'axes.facecolor': '#1a1d27',
    'axes.edgecolor': '#3d4166', 'axes.labelcolor': '#e0e0ff',
    'xtick.color': '#a0a0cc', 'ytick.color': '#a0a0cc',
    'text.color': '#e0e0ff', 'grid.color': '#2a2d40', 'grid.alpha': 0.5,
    'figure.titlesize': 16, 'axes.titlesize': 13, 'axes.labelsize': 11,
})
ACCENT = ['#6c8ebf','#82b366','#d79b00','#ae4132','#7b5ea7',
          '#00bcd4','#ff7043','#26a69a','#ef5350','#ab47bc']

# ============================================================
print("="*60)
print("1. DATA LOADING & CLEANING")
print("="*60)

df = pd.read_csv(os.path.join(DATA, 'GlobalWeatherRepository.csv'))
df['last_updated'] = pd.to_datetime(df['last_updated'])
df = df.sort_values('last_updated').reset_index(drop=True)

# Rename epa index to air_quality_index for convenience
df.rename(columns={'air_quality_us-epa-index': 'air_quality_index'}, inplace=True)

print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

missing = df.isnull().sum()
missing = missing[missing > 0]
print(f"\nMissing values:\n{missing if len(missing) else 'None'}")

# Impute missing numeric values
num_cols = [c for c in ['humidity','precip_mm','visibility_km','air_quality_index',
                         'air_quality_PM2.5','air_quality_Carbon_Monoxide',
                         'air_quality_Nitrogen_dioxide','uv_index','cloud'] if c in df.columns]
for col in num_cols:
    df[col] = df.groupby('location_name')[col].transform(lambda x: x.fillna(x.median()))

# Outlier capping
def cap_outliers(s, f=3.0):
    Q1,Q3 = s.quantile(0.25), s.quantile(0.75)
    IQR = Q3-Q1
    return s.clip(Q1-f*IQR, Q3+f*IQR)

for col in ['temperature_celsius','humidity','precip_mm','wind_kph','air_quality_index']:
    if col in df.columns:
        df[col] = cap_outliers(df[col])

# Feature engineering
df['month']     = df['last_updated'].dt.month
df['dayofyear'] = df['last_updated'].dt.dayofyear
df['year']      = df['last_updated'].dt.year
df['quarter']   = df['last_updated'].dt.quarter
df['season']    = df['month'].map({12:'Winter',1:'Winter',2:'Winter',
                                    3:'Spring',4:'Spring',5:'Spring',
                                    6:'Summer',7:'Summer',8:'Summer',
                                    9:'Autumn',10:'Autumn',11:'Autumn'})

# Derive continent from known countries
continent_map = {
    # North America
    'United States':'North America','Canada':'North America','Mexico':'North America',
    'Guatemala':'North America','Cuba':'North America','Haiti':'North America',
    'Dominican Republic':'North America','Honduras':'North America','Nicaragua':'North America',
    'El Salvador':'North America','Costa Rica':'North America','Panama':'North America',
    'Jamaica':'North America','Trinidad and Tobago':'North America',
    'Bahamas':'North America','Barbados':'North America','Belize':'North America',
    'Antigua and Barbuda':'North America','Saint Kitts and Nevis':'North America',
    'Saint Lucia':'North America','Saint Vincent and the Grenadines':'North America',
    'Grenada':'North America','Dominica':'North America',
    # South America
    'Brazil':'South America','Argentina':'South America','Colombia':'South America',
    'Chile':'South America','Peru':'South America','Venezuela':'South America',
    'Ecuador':'South America','Bolivia':'South America','Paraguay':'South America',
    'Uruguay':'South America','Guyana':'South America','Suriname':'South America',
    # Europe
    'United Kingdom':'Europe','Germany':'Europe','France':'Europe','Italy':'Europe',
    'Spain':'Europe','Netherlands':'Europe','Sweden':'Europe','Norway':'Europe',
    'Switzerland':'Europe','Poland':'Europe','Belgium':'Europe','Austria':'Europe',
    'Portugal':'Europe','Denmark':'Europe','Finland':'Europe','Greece':'Europe',
    'Czech Republic':'Europe','Romania':'Europe','Hungary':'Europe','Ukraine':'Europe',
    'Russia':'Europe','Turkey':'Europe','Serbia':'Europe','Croatia':'Europe',
    'Slovakia':'Europe','Bulgaria':'Europe','Belarus':'Europe','Moldova':'Europe',
    'Albania':'Europe','Bosnia and Herzegovina':'Europe','North Macedonia':'Europe',
    'Slovenia':'Europe','Montenegro':'Europe','Kosovo':'Europe','Lithuania':'Europe',
    'Latvia':'Europe','Estonia':'Europe','Iceland':'Europe','Ireland':'Europe',
    'Luxembourg':'Europe','Malta':'Europe','Cyprus':'Europe','Andorra':'Europe',
    'Monaco':'Europe','Liechtenstein':'Europe','San Marino':'Europe',
    'Vatican City':'Europe','Georgia':'Europe','Armenia':'Europe','Azerbaijan':'Europe',
    # Asia
    'China':'Asia','Japan':'Asia','India':'Asia','South Korea':'Asia',
    'Indonesia':'Asia','Thailand':'Asia','Vietnam':'Asia','Malaysia':'Asia',
    'Philippines':'Asia','Bangladesh':'Asia','Pakistan':'Asia','Sri Lanka':'Asia',
    'Nepal':'Asia','Myanmar':'Asia','Cambodia':'Asia','Singapore':'Asia',
    'Saudi Arabia':'Asia','United Arab Emirates':'Asia','Israel':'Asia',
    'Iran':'Asia','Iraq':'Asia','Kuwait':'Asia','Qatar':'Asia',
    'Afghanistan':'Asia','Bhutan':'Asia','Brunei Darussalam':'Asia',
    'Timor-Leste':'Asia','Laos':'Asia','Mongolia':'Asia','North Korea':'Asia',
    'Taiwan':'Asia','Hong Kong':'Asia','Macau':'Asia','Maldives':'Asia',
    'Oman':'Asia','Yemen':'Asia','Syria':'Asia','Jordan':'Asia','Lebanon':'Asia',
    'Palestine':'Asia','Bahrain':'Asia','Cyprus':'Asia','Kazakhstan':'Asia',
    'Uzbekistan':'Asia','Turkmenistan':'Asia','Tajikistan':'Asia','Kyrgyzstan':'Asia',
    # Oceania
    'Australia':'Oceania','New Zealand':'Oceania','Papua New Guinea':'Oceania',
    'Fiji':'Oceania','Solomon Islands':'Oceania','Vanuatu':'Oceania',
    'Samoa':'Oceania','Kiribati':'Oceania','Tonga':'Oceania','Palau':'Oceania',
    'Marshall Islands':'Oceania','Federated States of Micronesia':'Oceania',
    'Nauru':'Oceania','Tuvalu':'Oceania',
    # Africa
    'South Africa':'Africa','Nigeria':'Africa','Egypt':'Africa','Kenya':'Africa',
    'Ethiopia':'Africa','Ghana':'Africa','Tanzania':'Africa','Morocco':'Africa',
    'Algeria':'Africa','Tunisia':'Africa','Cameroon':'Africa','Senegal':'Africa',
    'Uganda':'Africa','Mozambique':'Africa','Madagascar':'Africa','Angola':'Africa',
    'Burkina Faso':'Africa','Mali':'Africa','Malawi':'Africa','Zambia':'Africa',
    'Zimbabwe':'Africa','Rwanda':'Africa','Guinea':'Africa','Benin':'Africa',
    'Burundi':'Africa','South Sudan':'Africa','Togo':'Africa','Sierra Leone':'Africa',
    'Liberia':'Africa','Central African Republic':'Africa','Mauritania':'Africa',
    'Eritrea':'Africa','Gambia':'Africa','Botswana':'Africa','Namibia':'Africa',
    'Gabon':'Africa','Lesotho':'Africa','Guinea-Bissau':'Africa',
    'Equatorial Guinea':'Africa','Mauritius':'Africa','Eswatini':'Africa',
    'Djibouti':'Africa','Comoros':'Africa','Cape Verde':'Africa',
    'Sao Tome and Principe':'Africa','Seychelles':'Africa','Libya':'Africa',
    'Sudan':'Africa','Somalia':'Africa','Chad':'Africa','Niger':'Africa',
    'Democratic Republic of the Congo':'Africa','Republic of the Congo':'Africa',
    "Cote d'Ivoire":'Africa','Ivory Coast':'Africa',
}
df['continent'] = df['country'].map(continent_map).fillna('Other')

print(f"\nAfter cleaning: {df.shape}")
print(f"Date range: {df['last_updated'].min().date()} -> {df['last_updated'].max().date()}")
print(f"Countries: {df['country'].nunique()}, Cities: {df['location_name'].nunique()}")

# ============================================================
print("\n"+"="*60)
print("2. EXPLORATORY DATA ANALYSIS")
print("="*60)

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Global Weather — Temperature & Precipitation Overview\n[PM Accelerator Tech Assessment]',
             fontsize=15, fontweight='bold')

# Temperature by continent
cont_order = df.groupby('continent')['temperature_celsius'].median().sort_values().index.tolist()
cont_order = [c for c in cont_order if c != 'Other']
bp_data = [df[df['continent']==c]['temperature_celsius'].dropna().values for c in cont_order]
bp = axes[0,0].boxplot(bp_data, patch_artist=True, medianprops=dict(color='white',linewidth=2))
for patch,color in zip(bp['boxes'], ACCENT):
    patch.set_facecolor(color); patch.set_alpha(0.75)
axes[0,0].set_xticklabels(cont_order, rotation=15, ha='right', fontsize=9)
axes[0,0].set_title('Temperature Distribution by Continent')
axes[0,0].set_ylabel('Temperature (°C)')
axes[0,0].grid(True, alpha=0.3)

# Monthly temp — top countries by record count
top6 = df['country'].value_counts().nlargest(6).index
monthly = df.groupby(['country','month'])['temperature_celsius'].mean().reset_index()
for i,c in enumerate(top6):
    sub = monthly[monthly['country']==c]
    axes[0,1].plot(sub['month'], sub['temperature_celsius'], marker='o',
                   color=ACCENT[i], label=c, linewidth=2, markersize=4)
axes[0,1].set_title('Monthly Avg Temperature — Top 6 Countries')
axes[0,1].set_xlabel('Month'); axes[0,1].set_ylabel('Temperature (°C)')
axes[0,1].legend(fontsize=7, ncol=2)
axes[0,1].set_xticks(range(1,13))
axes[0,1].set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D'])
axes[0,1].grid(True, alpha=0.3)

# Precipitation heatmap
prec_heat = df.groupby(['country','season'])['precip_mm'].mean().unstack(fill_value=0)
prec_heat = prec_heat.loc[prec_heat.mean(axis=1).nlargest(12).index]
sns.heatmap(prec_heat, ax=axes[0,2], cmap='YlOrRd', linewidths=0.4,
            linecolor='#0f1117', annot=True, fmt='.1f', annot_kws={'size':7},
            cbar_kws={'label':'Avg Precip (mm)'})
axes[0,2].set_title('Avg Precipitation by Country & Season')
axes[0,2].set_xticklabels(axes[0,2].get_xticklabels(), rotation=0)
axes[0,2].set_yticklabels(axes[0,2].get_yticklabels(), rotation=0, fontsize=8)

# Condition distribution
cond_counts = df['condition_text'].value_counts().nlargest(10)
axes[1,0].barh(cond_counts.index[::-1], cond_counts.values[::-1], color=ACCENT[:10])
axes[1,0].set_title('Top 10 Weather Conditions')
axes[1,0].set_xlabel('Count')
axes[1,0].grid(True, alpha=0.3, axis='x')

# Temp vs Humidity
sample = df.sample(min(5000,len(df)), random_state=42)
sc = axes[1,1].scatter(sample['humidity'], sample['temperature_celsius'],
                        c=sample['month'], cmap='plasma', alpha=0.4, s=6)
plt.colorbar(sc, ax=axes[1,1], label='Month')
axes[1,1].set_title('Temperature vs Humidity')
axes[1,1].set_xlabel('Humidity (%)'); axes[1,1].set_ylabel('Temperature (°C)')
axes[1,1].grid(True, alpha=0.3)

# Wind distribution
axes[1,2].hist(df['wind_kph'].dropna(), bins=50, color=ACCENT[0], alpha=0.8, edgecolor='#0f1117')
axes[1,2].axvline(df['wind_kph'].mean(), color='#ff7043', linestyle='--', linewidth=2,
                   label=f'Mean={df["wind_kph"].mean():.1f}')
axes[1,2].axvline(df['wind_kph'].median(), color='#26a69a', linestyle='--', linewidth=2,
                   label=f'Median={df["wind_kph"].median():.1f}')
axes[1,2].set_title('Wind Speed Distribution')
axes[1,2].set_xlabel('Wind Speed (km/h)'); axes[1,2].set_ylabel('Frequency')
axes[1,2].legend(); axes[1,2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT,'01_eda_overview.png'), dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("  ✓ Plot 1: EDA Overview")

# Correlation heatmap
fig, axes = plt.subplots(1,2, figsize=(18,8))
fig.suptitle('Correlation Analysis', fontsize=15, fontweight='bold')
num_feats = ['temperature_celsius','humidity','precip_mm','wind_kph','pressure_mb',
             'visibility_km','uv_index','air_quality_index','air_quality_PM2.5',
             'cloud','feels_like_celsius']
num_feats = [f for f in num_feats if f in df.columns]
corr = df[num_feats].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, ax=axes[0], mask=mask, cmap='coolwarm', center=0,
            annot=True, fmt='.2f', annot_kws={'size':8},
            square=True, linewidths=0.5, linecolor='#0f1117')
axes[0].set_title('Feature Correlation Matrix')
for i,var in enumerate(['humidity','pressure_mb','wind_kph','uv_index']):
    if var in df.columns:
        axes[1].scatter(df[var].sample(min(2000,len(df)),random_state=i),
                        df['temperature_celsius'].sample(min(2000,len(df)),random_state=i),
                        alpha=0.3, s=6, label=var, color=ACCENT[i])
axes[1].set_title('Temperature vs Key Variables')
axes[1].set_xlabel('Feature Value'); axes[1].set_ylabel('Temperature (°C)')
axes[1].legend(fontsize=9); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT,'02_correlation.png'), dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("  ✓ Plot 2: Correlation")

# Time series
daily_global = df.groupby('last_updated').agg(
    temp=('temperature_celsius','mean'),
    precip=('precip_mm','mean'),
    aqi=('air_quality_index','mean'),
).reset_index()
daily_global['temp_7d']  = daily_global['temp'].rolling(7).mean()
daily_global['temp_30d'] = daily_global['temp'].rolling(30).mean()

fig, axes = plt.subplots(3,1, figsize=(18,14))
fig.suptitle('Global Weather Time Series Trends', fontsize=15, fontweight='bold')
axes[0].fill_between(daily_global['last_updated'], daily_global['temp'], alpha=0.2, color=ACCENT[0])
axes[0].plot(daily_global['last_updated'], daily_global['temp_7d'], color=ACCENT[0], linewidth=1.5, label='7-day MA')
axes[0].plot(daily_global['last_updated'], daily_global['temp_30d'], color='#ff7043', linewidth=2.5, label='30-day MA')
axes[0].set_title('Global Average Temperature'); axes[0].set_ylabel('°C')
axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].bar(daily_global['last_updated'], daily_global['precip'], color=ACCENT[1], alpha=0.6, width=1)
axes[1].plot(daily_global['last_updated'], daily_global['precip'].rolling(30).mean(), color='white', linewidth=2)
axes[1].set_title('Global Average Daily Precipitation'); axes[1].set_ylabel('Precip (mm)'); axes[1].grid(True, alpha=0.3)
axes[2].plot(daily_global['last_updated'], daily_global['aqi'], color=ACCENT[3], alpha=0.5, linewidth=0.8)
axes[2].plot(daily_global['last_updated'], daily_global['aqi'].rolling(30).mean(), color=ACCENT[3], linewidth=2.5, label='30-day MA')
axes[2].set_title('Global Average Air Quality Index (EPA)'); axes[2].set_ylabel('AQI')
axes[2].set_xlabel('Date'); axes[2].legend(); axes[2].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT,'03_timeseries.png'), dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("  ✓ Plot 3: Time Series")

# ============================================================
print("\n"+"="*60)
print("3. ANOMALY DETECTION")
print("="*60)

feats_anom = [f for f in ['temperature_celsius','humidity','precip_mm','wind_kph',
                            'pressure_mb','air_quality_index'] if f in df.columns]
X_anom = df[feats_anom].dropna()
iso = IsolationForest(contamination=0.03, random_state=42, n_estimators=100)
labels = iso.fit_predict(X_anom)
df.loc[X_anom.index,'anomaly'] = labels
anomalies = df[df['anomaly']==-1]
normal    = df[df['anomaly']==1]
print(f"  Anomalies: {len(anomalies):,} ({len(anomalies)/len(df)*100:.1f}%)")

df['temp_zscore'] = np.abs(stats.zscore(df['temperature_celsius'].fillna(df['temperature_celsius'].mean())))
z_anom = df[df['temp_zscore']>3]
print(f"  Z-score anomalies: {len(z_anom):,}")

fig, axes = plt.subplots(1,3, figsize=(20,7))
fig.suptitle('Anomaly Detection — Isolation Forest & Z-Score', fontsize=15, fontweight='bold')
n_samp = min(3000, len(normal)); a_samp = min(300, len(anomalies))
axes[0].scatter(normal['temperature_celsius'].sample(n_samp,random_state=42),
                normal['humidity'].sample(n_samp,random_state=42),
                c='#6c8ebf', alpha=0.3, s=6, label='Normal')
axes[0].scatter(anomalies['temperature_celsius'].sample(a_samp,random_state=42),
                anomalies['humidity'].sample(a_samp,random_state=42),
                c='#ef5350', alpha=0.8, s=25, marker='x', label='Anomaly', linewidths=1.5)
axes[0].set_title('Temp vs Humidity Anomalies'); axes[0].set_xlabel('Temperature (°C)')
axes[0].set_ylabel('Humidity (%)'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].scatter(normal['precip_mm'].sample(n_samp,random_state=1),
                normal['wind_kph'].sample(n_samp,random_state=1),
                c='#6c8ebf', alpha=0.3, s=6, label='Normal')
axes[1].scatter(anomalies['precip_mm'].sample(a_samp,random_state=1),
                anomalies['wind_kph'].sample(a_samp,random_state=1),
                c='#ef5350', alpha=0.8, s=25, marker='x', label='Anomaly', linewidths=1.5)
axes[1].set_title('Precip vs Wind Anomalies'); axes[1].set_xlabel('Precipitation (mm)')
axes[1].set_ylabel('Wind Speed (km/h)'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

anom_country = anomalies['country'].value_counts().nlargest(10)
axes[2].barh(anom_country.index[::-1], anom_country.values[::-1], color=ACCENT[3])
axes[2].set_title('Anomaly Count by Country (Top 10)'); axes[2].set_xlabel('Count')
axes[2].grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig(os.path.join(OUT,'04_anomaly_detection.png'), dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("  ✓ Plot 4: Anomaly Detection")

# ============================================================
print("\n"+"="*60)
print("4. CLIMATE ANALYSIS")
print("="*60)

fig, axes = plt.subplots(2,2, figsize=(18,12))
fig.suptitle('Climate Analysis — Long-term Patterns & Regional Variations', fontsize=15, fontweight='bold')

yearly_cont = df.groupby(['year','continent'])['temperature_celsius'].mean().reset_index()
for i,cont in enumerate([c for c in yearly_cont['continent'].unique() if c!='Other']):
    sub = yearly_cont[yearly_cont['continent']==cont]
    axes[0,0].plot(sub['year'], sub['temperature_celsius'], marker='D',
                   color=ACCENT[i], linewidth=2.5, markersize=8, label=cont)
axes[0,0].set_title('Annual Avg Temperature by Continent')
axes[0,0].set_xlabel('Year'); axes[0,0].set_ylabel('Temperature (°C)')
axes[0,0].legend(fontsize=8); axes[0,0].grid(True, alpha=0.3)

season_cont = df[df['continent']!='Other'].groupby(['continent','season'])['temperature_celsius'].mean().unstack()
season_cont.plot(kind='bar', ax=axes[0,1], color=ACCENT[:4], alpha=0.85, width=0.7)
axes[0,1].set_title('Avg Temperature by Continent & Season')
axes[0,1].set_xlabel('Continent'); axes[0,1].set_ylabel('Temperature (°C)')
axes[0,1].legend(title='Season', fontsize=8); axes[0,1].tick_params(axis='x', rotation=15)
axes[0,1].grid(True, alpha=0.3, axis='y')

yearly_prec = df[df['continent']!='Other'].groupby(['year','continent'])['precip_mm'].sum().reset_index()
conts = [c for c in yearly_prec['continent'].unique() if c!='Other']
years = sorted(yearly_prec['year'].unique())
x = np.arange(len(years))
w = 0.8/len(conts)
for i,cont in enumerate(conts):
    sub = yearly_prec[yearly_prec['continent']==cont]
    axes[1,0].bar(x + i*w, sub['precip_mm'].values[:len(years)], width=w,
                   color=ACCENT[i], alpha=0.85, label=cont)
axes[1,0].set_xticks(x+w*len(conts)/2); axes[1,0].set_xticklabels(years)
axes[1,0].set_title('Annual Total Precipitation by Continent')
axes[1,0].set_ylabel('Total Precipitation (mm)')
axes[1,0].legend(fontsize=8); axes[1,0].grid(True, alpha=0.3, axis='y')

city_std = df.groupby('location_name')['temperature_celsius'].std().nlargest(15)
axes[1,1].barh(city_std.index[::-1], city_std.values[::-1], color=ACCENT)
axes[1,1].set_title('Most Variable Cities\n(Std Dev of Temperature)')
axes[1,1].set_xlabel('Std Dev (°C)'); axes[1,1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(os.path.join(OUT,'05_climate_analysis.png'), dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("  ✓ Plot 5: Climate Analysis")

# ============================================================
print("\n"+"="*60)
print("5. AIR QUALITY ANALYSIS")
print("="*60)

fig, axes = plt.subplots(2,3, figsize=(20,12))
fig.suptitle('Environmental Impact — Air Quality & Weather Correlations', fontsize=15, fontweight='bold')

aqi_country = df.groupby('country')['air_quality_index'].mean().sort_values(ascending=False).head(15)
colors_aqi = ['#ef5350' if v>3 else '#ffa726' if v>2 else '#66bb6a' for v in aqi_country.values]
axes[0,0].barh(aqi_country.index[::-1], aqi_country.values[::-1], color=colors_aqi[::-1])
axes[0,0].set_title('Avg EPA Air Quality Index by Country\n(1=Good, 6=Hazardous)')
axes[0,0].set_xlabel('EPA AQI (lower = better)'); axes[0,0].grid(True, alpha=0.3, axis='x')

sample_aq = df.sample(min(5000,len(df)), random_state=42)
sc = axes[0,1].scatter(sample_aq['temperature_celsius'], sample_aq['air_quality_index'],
                        c=sample_aq['humidity'], cmap='RdYlGn_r', alpha=0.5, s=8)
plt.colorbar(sc, ax=axes[0,1], label='Humidity %')
axes[0,1].set_title('AQI vs Temperature'); axes[0,1].set_xlabel('Temperature (°C)')
axes[0,1].set_ylabel('EPA AQI'); axes[0,1].grid(True, alpha=0.3)

if 'air_quality_PM2.5' in df.columns:
    pm_season = df[df['continent']!='Other'].groupby(['season','continent'])['air_quality_PM2.5'].mean().unstack(fill_value=0)
    pm_season.plot(kind='bar', ax=axes[0,2], color=ACCENT[:6], alpha=0.85, width=0.7)
    axes[0,2].set_title('PM2.5 by Season & Continent')
    axes[0,2].set_ylabel('PM2.5 (µg/m³)'); axes[0,2].tick_params(axis='x', rotation=15)
    axes[0,2].legend(title='Continent', fontsize=7, ncol=2); axes[0,2].grid(True, alpha=0.3, axis='y')

aq_corr_feats = [f for f in ['temperature_celsius','humidity','wind_kph','pressure_mb',
                               'visibility_km','precip_mm','cloud'] if f in df.columns]
aq_corrs = df[aq_corr_feats+['air_quality_index']].corr()['air_quality_index'].drop('air_quality_index').sort_values()
colors_corr = ['#ef5350' if v<0 else '#66bb6a' for v in aq_corrs.values]
axes[1,0].barh(aq_corrs.index, aq_corrs.values, color=colors_corr)
axes[1,0].axvline(0, color='white', linewidth=0.8)
axes[1,0].set_title('Correlation with Air Quality Index')
axes[1,0].set_xlabel('Pearson Correlation'); axes[1,0].grid(True, alpha=0.3, axis='x')

if 'air_quality_Nitrogen_dioxide' in df.columns:
    axes[1,1].scatter(df['wind_kph'].sample(min(3000,len(df)),random_state=5),
                       df['air_quality_Nitrogen_dioxide'].sample(min(3000,len(df)),random_state=5),
                       alpha=0.3, s=6, color=ACCENT[4])
    z_c = np.polyfit(df['wind_kph'].dropna(), df['air_quality_Nitrogen_dioxide'].dropna(), 1)
    tx = np.linspace(0, df['wind_kph'].max(), 100)
    axes[1,1].plot(tx, np.polyval(z_c,tx), color='white', linewidth=2, label='Trend')
    axes[1,1].set_title('NO₂ vs Wind Speed')
    axes[1,1].set_xlabel('Wind Speed (km/h)'); axes[1,1].set_ylabel('NO₂')
    axes[1,1].legend(); axes[1,1].grid(True, alpha=0.3)

monthly_aqi = df.groupby('month')['air_quality_index'].mean()
axes[1,2].fill_between(range(1,13), monthly_aqi.values, alpha=0.4, color=ACCENT[3])
axes[1,2].plot(range(1,13), monthly_aqi.values, 'o-', color=ACCENT[3], linewidth=2.5, markersize=7)
axes[1,2].set_xticks(range(1,13))
axes[1,2].set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'], rotation=30)
axes[1,2].set_title('Monthly Average Air Quality Index')
axes[1,2].set_ylabel('EPA AQI'); axes[1,2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT,'06_air_quality.png'), dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("  ✓ Plot 6: Air Quality")

# ============================================================
print("\n"+"="*60)
print("6. SPATIAL ANALYSIS")
print("="*60)

fig, axes = plt.subplots(1,2, figsize=(20,9))
fig.suptitle('Geographical Weather Patterns — Spatial Analysis', fontsize=15, fontweight='bold')

city_summary = df.groupby('location_name').agg(
    lat=('latitude','mean'), lon=('longitude','mean'),
    temp=('temperature_celsius','mean'), precip=('precip_mm','mean'),
    aqi=('air_quality_index','mean'), country=('country','first'),
).reset_index()

sc1 = axes[0].scatter(city_summary['lon'], city_summary['lat'],
                       c=city_summary['temp'], cmap='RdYlBu_r',
                       s=city_summary['precip']*8+20, alpha=0.8,
                       edgecolors='white', linewidth=0.3)
plt.colorbar(sc1, ax=axes[0], label='Avg Temperature (°C)')
axes[0].set_title('Global City Temperature Map\n(bubble size = precipitation)')
axes[0].set_xlabel('Longitude'); axes[0].set_ylabel('Latitude')
axes[0].axhline(0,  color='#6c8ebf', linestyle='--', alpha=0.4, label='Equator')
axes[0].axhline(23.5, color='#ffa726', linestyle=':', alpha=0.4, label='Tropics')
axes[0].axhline(-23.5, color='#ffa726', linestyle=':', alpha=0.4)
axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)
for _,row in city_summary.iterrows():
    axes[0].annotate(row['location_name'], (row['lon'],row['lat']), fontsize=5, alpha=0.6, ha='center', va='bottom')

sc2 = axes[1].scatter(city_summary['lon'], city_summary['lat'],
                       c=city_summary['aqi'], cmap='RdYlGn_r',
                       s=80, alpha=0.85, edgecolors='white', linewidth=0.3)
plt.colorbar(sc2, ax=axes[1], label='Avg EPA AQI')
axes[1].set_title('Global Air Quality Map')
axes[1].set_xlabel('Longitude'); axes[1].set_ylabel('Latitude')
axes[1].grid(True, alpha=0.3)
for _,row in city_summary.iterrows():
    axes[1].annotate(row['location_name'], (row['lon'],row['lat']), fontsize=5, alpha=0.6, ha='center', va='bottom')

plt.tight_layout()
plt.savefig(os.path.join(OUT,'07_spatial_analysis.png'), dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("  ✓ Plot 7: Spatial Analysis")

# ============================================================
print("\n"+"="*60)
print("7. FORECASTING — MULTIPLE MODELS")
print("="*60)

# Pick city with most records
ts_city = df['location_name'].value_counts().idxmax()
ts_df = df[df['location_name']==ts_city].groupby('last_updated')['temperature_celsius'].mean()
ts_df = ts_df.asfreq('D').interpolate()
print(f"  Forecasting city: {ts_city} | {len(ts_df)} days")

test_size = min(90, int(len(ts_df)*0.2))
train_ts = ts_df.iloc[:-test_size]
test_ts  = ts_df.iloc[-test_size:]

results = {}
mae_scores = {}
rmse_scores = {}

# ARIMA
try:
    adf_p = adfuller(train_ts.dropna())[1]
    d = 0 if adf_p < 0.05 else 1
    arima_fit = ARIMA(train_ts, order=(5,d,2)).fit()
    pred = arima_fit.forecast(steps=test_size)
    pred.index = test_ts.index
    results['ARIMA'] = pred
    mae_scores['ARIMA']  = mean_absolute_error(test_ts, pred)
    rmse_scores['ARIMA'] = np.sqrt(mean_squared_error(test_ts, pred))
    print(f"  ARIMA   MAE:{mae_scores['ARIMA']:.3f}  RMSE:{rmse_scores['ARIMA']:.3f}")
except Exception as e:
    print(f"  ARIMA failed: {e}")

# Holt-Winters
try:
    hw_fit = ExponentialSmoothing(train_ts, trend='add', seasonal='add', seasonal_periods=7).fit(optimized=True)
    pred = hw_fit.forecast(test_size)
    pred.index = test_ts.index
    results['Holt-Winters'] = pred
    mae_scores['Holt-Winters']  = mean_absolute_error(test_ts, pred)
    rmse_scores['Holt-Winters'] = np.sqrt(mean_squared_error(test_ts, pred))
    print(f"  HW ETS  MAE:{mae_scores['Holt-Winters']:.3f}  RMSE:{rmse_scores['Holt-Winters']:.3f}")
except Exception as e:
    print(f"  HW ETS failed: {e}")

# ML features
def make_ml_features(series, lags=14):
    dfx = pd.DataFrame({'y': series})
    for lag in range(1, lags+1):
        dfx[f'lag_{lag}'] = dfx['y'].shift(lag)
    for w in [7,14,30]:
        dfx[f'roll_mean_{w}'] = dfx['y'].shift(1).rolling(w).mean()
        dfx[f'roll_std_{w}']  = dfx['y'].shift(1).rolling(w).std()
    dfx['sin_doy'] = np.sin(2*np.pi*dfx.index.dayofyear/365)
    dfx['cos_doy'] = np.cos(2*np.pi*dfx.index.dayofyear/365)
    dfx['month']   = dfx.index.month
    return dfx.dropna()

full_feat  = make_ml_features(ts_df)
feat_cols  = [c for c in full_feat.columns if c != 'y']
train_feat = full_feat[full_feat.index <= train_ts.index[-1]]
test_feat  = full_feat[full_feat.index > train_ts.index[-1]]
X_tr, y_tr = train_feat[feat_cols], train_feat['y']
X_te, y_te = test_feat[feat_cols],  test_feat['y']

for name, model in [
    ('XGBoost',      xgb.XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42, verbosity=0)),
    ('LightGBM',     lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=42, verbose=-1)),
    ('RandomForest', RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1)),
]:
    model.fit(X_tr, y_tr)
    pred = pd.Series(model.predict(X_te), index=X_te.index)
    results[name] = pred
    mae_scores[name]  = mean_absolute_error(y_te, pred)
    rmse_scores[name] = np.sqrt(mean_squared_error(y_te, pred))
    r2 = r2_score(y_te, pred)
    r2_str = f"{r2:.3f}" if abs(r2) < 1e6 else "N/A (near-constant series)"
    print(f"  {name:<14} MAE:{mae_scores[name]:.3f}  RMSE:{rmse_scores[name]:.3f}  R²:{r2_str}")

# Ensemble
ml_keys = ['XGBoost','LightGBM','RandomForest']
if all(k in results for k in ml_keys):
    ens = sum(results[k] for k in ml_keys) / 3
    results['Ensemble'] = ens
    mae_scores['Ensemble']  = mean_absolute_error(y_te, ens)
    rmse_scores['Ensemble'] = np.sqrt(mean_squared_error(y_te, ens))
    print(f"  {'Ensemble':<14} MAE:{mae_scores['Ensemble']:.3f}  RMSE:{rmse_scores['Ensemble']:.3f}")

# Forecast plots
forecast_colors = {'ARIMA':'#ffa726','Holt-Winters':'#ab47bc','XGBoost':'#ef5350',
                   'LightGBM':'#26a69a','RandomForest':'#42a5f5','Ensemble':'#66bb6a'}
n_models = len(results)
cols = 3; rows = (n_models + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(20, rows*5))
axes = axes.flatten()
fig.suptitle(f'Temperature Forecasting — {ts_city}', fontsize=15, fontweight='bold')
context = ts_df.iloc[-180:]
for i, (name, pred) in enumerate(results.items()):
    axes[i].plot(context.index, context.values, color='#6c8ebf', linewidth=1.2, alpha=0.6, label='Historical')
    axes[i].axvline(test_ts.index[0], color='white', linestyle='--', alpha=0.4)
    axes[i].plot(test_ts.index, test_ts.values, color='white', linewidth=2, label='Actual', zorder=5)
    valid = pred.dropna()
    if len(valid):
        axes[i].plot(valid.index, valid.values, color=forecast_colors.get(name,'#ff7043'), linewidth=2, label=name, zorder=6)
    axes[i].set_title(name); axes[i].legend(fontsize=8)
    axes[i].set_ylabel('°C'); axes[i].grid(True, alpha=0.3)
for j in range(i+1, len(axes)):
    axes[j].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUT,'08_forecasts.png'), dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("  ✓ Plot 8: Forecasts")

# Model comparison
fig, axes = plt.subplots(1,2, figsize=(16,6))
fig.suptitle('Model Performance Comparison', fontsize=15, fontweight='bold')
mae_s = pd.Series(mae_scores).sort_values()
rmse_s = pd.Series(rmse_scores).sort_values()
mae_s.plot(kind='barh', ax=axes[0], color=[forecast_colors.get(m,'#6c8ebf') for m in mae_s.index])
axes[0].set_title('Mean Absolute Error (lower = better)'); axes[0].set_xlabel('MAE (°C)')
axes[0].grid(True, alpha=0.3, axis='x')
for i,v in enumerate(mae_s.values):
    axes[0].text(v+0.01, i, f'{v:.3f}', va='center', fontsize=9)
rmse_s.plot(kind='barh', ax=axes[1], color=[forecast_colors.get(m,'#6c8ebf') for m in rmse_s.index])
axes[1].set_title('Root Mean Squared Error (lower = better)'); axes[1].set_xlabel('RMSE (°C)')
axes[1].grid(True, alpha=0.3, axis='x')
for i,v in enumerate(rmse_s.values):
    axes[1].text(v+0.01, i, f'{v:.3f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT,'09_model_comparison.png'), dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("  ✓ Plot 9: Model Comparison")

# ============================================================
print("\n"+"="*60)
print("8. FEATURE IMPORTANCE")
print("="*60)

all_feats = [f for f in ['humidity','precip_mm','wind_kph','pressure_mb','visibility_km',
                           'uv_index','cloud','gust_kph',
                           'air_quality_index','air_quality_PM2.5','month','dayofyear'] if f in df.columns]
target = 'temperature_celsius'
model_df2 = df[all_feats+[target]].dropna()
X = model_df2[all_feats]; y = model_df2[target]
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X, y, test_size=0.2, random_state=42)

xgb2 = xgb.XGBRegressor(n_estimators=200, random_state=42, verbosity=0)
xgb2.fit(X_tr2, y_tr2)
fi_xgb = pd.Series(xgb2.feature_importances_, index=all_feats).sort_values(ascending=False)

lgb2 = lgb.LGBMRegressor(n_estimators=200, random_state=42, verbose=-1)
lgb2.fit(X_tr2, y_tr2)
fi_lgb = pd.Series(lgb2.feature_importances_, index=all_feats).sort_values(ascending=False)

explainer = shap.TreeExplainer(xgb2)
shap_vals  = explainer.shap_values(X_te2.sample(min(500,len(X_te2)), random_state=42))
mean_shap  = pd.Series(np.abs(shap_vals).mean(axis=0), index=all_feats).sort_values(ascending=False)

fig, axes = plt.subplots(1,3, figsize=(22,8))
fig.suptitle('Feature Importance — Multiple Techniques', fontsize=15, fontweight='bold')
fi_xgb.plot(kind='barh', ax=axes[0], color=ACCENT[0], alpha=0.85)
axes[0].set_title('XGBoost Feature Importance (gain)'); axes[0].invert_yaxis(); axes[0].grid(True, alpha=0.3, axis='x')
fi_lgb.plot(kind='barh', ax=axes[1], color=ACCENT[1], alpha=0.85)
axes[1].set_title('LightGBM Feature Importance (splits)'); axes[1].invert_yaxis(); axes[1].grid(True, alpha=0.3, axis='x')
mean_shap.plot(kind='barh', ax=axes[2], color=ACCENT[4], alpha=0.85)
axes[2].set_title('SHAP Mean |Value|'); axes[2].invert_yaxis(); axes[2].grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig(os.path.join(OUT,'10_feature_importance.png'), dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("  ✓ Plot 10: Feature Importance")

# ============================================================
print("\n"+"="*60)
print("9. GEOGRAPHICAL PATTERNS")
print("="*60)

fig, axes = plt.subplots(2,2, figsize=(20,14))
fig.suptitle('Geographical Weather Patterns — Country & Continent Analysis', fontsize=15, fontweight='bold')

valid_conts = [c for c in df['continent'].unique() if c != 'Other']
vp_data = [df[df['continent']==c]['temperature_celsius'].values for c in valid_conts]
vp = axes[0,0].violinplot(vp_data, showmedians=True)
for i,(pc,color) in enumerate(zip(vp['bodies'], ACCENT)):
    pc.set_facecolor(color); pc.set_alpha(0.7)
vp['cmedians'].set_color('white')
axes[0,0].set_xticks(range(1, len(valid_conts)+1))
axes[0,0].set_xticklabels(valid_conts, rotation=15)
axes[0,0].set_title('Temperature Distribution by Continent (Violin)')
axes[0,0].set_ylabel('Temperature (°C)'); axes[0,0].grid(True, alpha=0.3)

top_hot  = df.groupby('country')['temperature_celsius'].mean().nlargest(8)
top_cold = df.groupby('country')['temperature_celsius'].mean().nsmallest(7)
combined = pd.concat([top_hot, top_cold]).sort_values()
colors_t = ['#42a5f5' if v<15 else '#ef5350' if v>25 else '#ffa726' for v in combined.values]
axes[0,1].barh(combined.index, combined.values, color=colors_t)
axes[0,1].axvline(0, color='white', linewidth=0.8)
axes[0,1].set_title('Hottest & Coldest Countries (Avg Temp)')
axes[0,1].set_xlabel('Temperature (°C)'); axes[0,1].grid(True, alpha=0.3, axis='x')

cont_profile = df[df['continent']!='Other'].groupby('continent').agg(
    Temp=('temperature_celsius', lambda x: (x.mean()-x.min())/(x.max()-x.min()+1e-9)),
    Humidity=('humidity', lambda x: x.mean()/100),
    Wind=('wind_kph', lambda x: x.mean()/df['wind_kph'].max()),
    AQI_inv=('air_quality_index', lambda x: 1-x.mean()/df['air_quality_index'].max()),
    Precip=('precip_mm', lambda x: x.mean()/df['precip_mm'].max()),
)
cont_profile.plot(kind='bar', ax=axes[1,0], color=ACCENT[:5], alpha=0.85, width=0.8)
axes[1,0].set_title('Normalized Weather Profile by Continent')
axes[1,0].set_ylabel('Normalized Score')
axes[1,0].tick_params(axis='x', rotation=15)
axes[1,0].legend(fontsize=8); axes[1,0].grid(True, alpha=0.3, axis='y')

country_summary = df.groupby('country').agg(
    temp=('temperature_celsius','mean'),
    aqi=('air_quality_index','mean'),
    precip=('precip_mm','mean'),
    continent=('continent','first'),
).reset_index()
cont_colors = {c: ACCENT[i] for i,c in enumerate(country_summary['continent'].unique())}
for cont in country_summary['continent'].unique():
    sub = country_summary[country_summary['continent']==cont]
    axes[1,1].scatter(sub['temp'], sub['aqi'], s=sub['precip']*20+40,
                       color=cont_colors.get(cont, '#aaaaaa'), alpha=0.75,
                       label=cont, edgecolors='white', linewidth=0.5)
for _,row in country_summary.iterrows():
    axes[1,1].annotate(row['country'][:3], (row['temp'],row['aqi']), fontsize=7, alpha=0.8)
axes[1,1].set_title('Country: Temp vs AQI\n(bubble size = precipitation)')
axes[1,1].set_xlabel('Avg Temperature (°C)'); axes[1,1].set_ylabel('Avg EPA AQI')
axes[1,1].legend(fontsize=8, ncol=2); axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT,'11_geographical_patterns.png'), dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("  ✓ Plot 11: Geographical Patterns")

# ============================================================
print("\n"+"="*60)
print("10. SUMMARY DASHBOARD")
print("="*60)

fig = plt.figure(figsize=(22,14))
fig.patch.set_facecolor('#0a0c14')
gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.4)

ax_title = fig.add_subplot(gs[0,:])
ax_title.set_facecolor('#1a1d27')
ax_title.text(0.5, 0.72, 'Global Weather Trend Forecasting — Advanced Assessment',
               ha='center', va='center', fontsize=18, fontweight='bold',
               color='#e0e0ff', transform=ax_title.transAxes)
ax_title.text(0.5, 0.28,
               'PM Accelerator | #1 PM Training Program | Hands-on Training • Mentorship • Community',
               ha='center', va='center', fontsize=10, color='#82b366',
               style='italic', transform=ax_title.transAxes)
ax_title.set_xticks([]); ax_title.set_yticks([])
for spine in ax_title.spines.values(): spine.set_color('#3d4166')

best_model = min(mae_scores, key=mae_scores.get) if mae_scores else 'N/A'
best_mae   = f"{mae_scores[best_model]:.2f}°C" if mae_scores else 'N/A'

kpis = [
    ('Total Records',   f'{len(df):,}',                          '#6c8ebf'),
    ('Countries',       str(df['country'].nunique()),             '#82b366'),
    ('Cities',          str(df['location_name'].nunique()),       '#d79b00'),
    ('Date Range',      f'{df["year"].min()}–{df["year"].max()}', '#ae4132'),
    ('Avg Temp',        f'{df["temperature_celsius"].mean():.1f}°C','#7b5ea7'),
    ('Best Model\nMAE', f'{best_model}\n{best_mae}',              '#26a69a'),
    ('Anomalies',       f'{len(anomalies):,}\n({len(anomalies)/len(df)*100:.1f}%)', '#ef5350'),
    ('Features',        str(len(df.columns)),                    '#ffa726'),
]
for i,(label,val,color) in enumerate(kpis):
    row,col = 1+i//4, i%4
    ax = fig.add_subplot(gs[row,col])
    ax.set_facecolor(color+'33')
    ax.text(0.5,0.65, val, ha='center', va='center', fontsize=16, fontweight='bold',
             color=color, transform=ax.transAxes)
    ax.text(0.5,0.2, label, ha='center', va='center', fontsize=9,
             color='#a0a0cc', transform=ax.transAxes)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(color); spine.set_linewidth(1.5)

plt.savefig(os.path.join(OUT,'00_dashboard.png'), dpi=150, bbox_inches='tight', facecolor='#0a0c14')
plt.close()
print("  ✓ Plot 0: Dashboard")

# Save metrics
metrics_df = pd.DataFrame({'Model': list(mae_scores.keys()),
                             'MAE':   list(mae_scores.values()),
                             'RMSE':  list(rmse_scores.values())})
metrics_df.to_csv(os.path.join(OUTF,'model_metrics.csv'), index=False)

print("\n"+"="*60)
print("ALL ANALYSES COMPLETE")
print(f"  Plots  → {OUT}/")
print(f"  Metrics → {OUTF}/model_metrics.csv")
print("="*60)
print("\nModel Results:")
print(metrics_df.to_string(index=False))
