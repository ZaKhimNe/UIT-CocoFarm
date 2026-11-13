import numpy as np
import pandas as pd
import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py

raw_weather_path = os.path.join(paths.INTERIM, "weather", "weather_despiked")
original_weather_path = os.path.join(paths.RAW, "weather")
processed_path = os.path.join(paths.INTERIM, "weather", "weather_clean")
os.makedirs(processed_path, exist_ok=True)

# Khí hậu nền (climatology) chỉ tính trên giai đoạn nằm trọn trong tập train của cả 4 dataset
# (dữ liệu 2004–2026 -> val sớm nhất bắt đầu ~01/2020) -> dị thường ở val/test không dùng thông tin tương lai.
CLIM_START, CLIM_END = "2003-01-01", "2018-12-31"

def doy_climatology_anomaly(series, smooth_days=31):
    """Dị thường = giá trị - trung bình cùng ngày-trong-năm giai đoạn CLIM_START..CLIM_END.
    Hồ sơ 365 ngày được làm mượt vòng (±15 ngày) vì chỉ có 16 năm nền — center=True ở đây làm mượt
    theo trục ngày-trong-năm của một hồ sơ cố định, không phải theo trục thời gian nên không gây leak."""
    base = series.loc[CLIM_START:CLIM_END]
    clim = base.groupby(np.minimum(base.index.dayofyear, 365)).mean().reindex(range(1, 366))
    pad = smooth_days // 2
    clim = pd.concat([clim.iloc[-pad:], clim, clim.iloc[:pad]])
    clim = clim.rolling(window=smooth_days, center=True, min_periods=1).mean().iloc[pad:-pad]
    return series - clim.reindex(np.minimum(series.index.dayofyear, 365)).values

def preprocess_weather_file(file_name):
    df = pd.read_csv(os.path.join(raw_weather_path, file_name))
    
    # Đồng bộ timezone utc=True để chuẩn hóa dữ liệu ngày tháng
    df['date'] = pd.to_datetime(df['date'], utc=True)
    df = df.sort_values('date').set_index('date')

    print(f"\n--- Missing values trong {file_name} ---")
    print(df.isnull().sum())

    weather_cols = ['temperature_2m_max', 'temperature_2m_min', 'vpd_max', 'et0_fao_evapotranspiration']
    existing_cols = [col for col in weather_cols if col in df.columns]
    
    if existing_cols:
        df[existing_cols] = df[existing_cols].ffill()

    # Xử lý lượng mưa (điền 0 nếu không có mưa)
    if 'precipitation_sum' in df.columns:
        df['precipitation_sum'] = df['precipitation_sum'].fillna(0)
        
    # Tích hợp TOÀN BỘ các đặc trưng trượt (Rolling Features) phong phú
    if 'temperature_2m_max' in df.columns:
        df['temp_max_rolling_7d'] = df['temperature_2m_max'].rolling(window=7).mean()
        df['temp_max_rolling_14d'] = df['temperature_2m_max'].rolling(window=14).mean()
        df['temp_max_cumsum_30d'] = df['temperature_2m_max'].rolling(window=30).sum()
        df['temp_max_diff_1d'] = df['temperature_2m_max'].diff()
        df['temp_max_std_7d'] = df['temperature_2m_max'].rolling(window=7).std()
    
    if 'precipitation_sum' in df.columns:
        df['precip_sum_rolling_7d'] = df['precipitation_sum'].rolling(window=7).sum()
        df['precip_sum_rolling_14d'] = df['precipitation_sum'].rolling(window=14).sum()
        df['precip_cumsum_30d'] = df['precipitation_sum'].rolling(window=30).sum()
        df['precip_diff_1d'] = df['precipitation_sum'].diff()
        df['precip_std_7d'] = df['precipitation_sum'].rolling(window=7).std()
        df['dry_days_7d'] = (df['precipitation_sum'].rolling(window=7).sum() == 0).astype(int)
    
    if 'et0_fao_evapotranspiration' in df.columns:
        df['et0_rolling_7d'] = df['et0_fao_evapotranspiration'].rolling(window=7).mean()
        df['et0_cumsum_30d'] = df['et0_fao_evapotranspiration'].rolling(window=30).sum()

    # ── Đặc trưng nông học (stress cây trồng) ───────────────────────────────
    if {'temperature_2m_max', 'temperature_2m_min'}.issubset(df.columns):
        # Cực trị lấy từ file RAW: MIQR ở bước 05 coi đợt lạnh < 7 ngày là "gai nhiễu" và xóa mất
        # sự kiện thật (vd. sương giá 20/07/2021 ở Cerrado Mineiro, 11/08/2024 ở Mogiana)
        raw = pd.read_csv(os.path.join(original_weather_path, file_name.replace("despiked_", "", 1)))
        raw['date'] = pd.to_datetime(raw['date'], utc=True).dt.normalize()
        raw = raw.set_index('date').reindex(df.index)
        df['tmin_min_7d'] = raw['temperature_2m_min'].rolling(window=7).min()
        # Ngưỡng 6°C (không phải 0°C): lưới ERA5 0.25° làm mượt cực trị — 2010–2025 chỉ có 1 ngày ≤ 3°C,
        # nhiệt độ 2m ~6°C tương ứng nguy cơ sương giá mặt đất (bắt được 2019, 2021, 2022, 2024)
        df['frost_risk_days_30d'] = (raw['temperature_2m_min'] <= 6.0).rolling(window=30).sum()
        df['heat_days_30d'] = (raw['temperature_2m_max'] >= 32.0).rolling(window=30).sum()   # stress nhiệt ra hoa / trổ cờ

        # Growing Degree Days phương pháp 86/50°F: nhiệt độ kẹp trong [10, 30]°C
        tmax, tmin = df['temperature_2m_max'], df['temperature_2m_min']
        gdd = (tmax.clip(10, 30) + tmin.clip(10, 30)) / 2 - 10
        df['gdd_30d'] = gdd.rolling(window=30).sum()
        df['temp_max_anom_7d'] = doy_climatology_anomaly(df['temp_max_rolling_7d'])

    if {'precipitation_sum', 'et0_fao_evapotranspiration'}.issubset(df.columns):
        water_balance = df['precipitation_sum'] - df['et0_fao_evapotranspiration']   # P - ET0 (thiếu/thừa nước)
        df['water_balance_30d'] = water_balance.rolling(window=30).sum()
        df['water_balance_90d'] = water_balance.rolling(window=90).sum()
        df['precip_anom_30d'] = doy_climatology_anomaly(df['precip_cumsum_30d'])
        df['water_balance_anom_90d'] = doy_climatology_anomaly(df['water_balance_90d'])

    if 'vpd_max' in df.columns:
        df['vpd_mean_7d'] = df['vpd_max'].rolling(window=7).mean()

    # Loại bỏ các hàng NaN sinh ra do cửa sổ trượt và reset index
    df = df.dropna()
    df = df.reset_index()
    return df

if __name__ == "__main__":
    print("BẮT ĐẦU QUÉT THƯ MỤC...")

    if not os.path.exists(raw_weather_path):
        print(f"Không tìm thấy thư mục đầu vào: {raw_weather_path}")
    else:
        for file_name in os.listdir(raw_weather_path):
            if file_name.endswith(".csv"):
                cleaned_df = preprocess_weather_file(file_name)
                
                save_name = f"clean_{file_name}"
                save_path = os.path.join(processed_path, save_name)
                
                cleaned_df.to_csv(save_path, index=False)
                print(f">> Đã xử lý và lưu thành công: {save_name}")

        print("\nHOÀN THÀNH TOÀN BỘ!")