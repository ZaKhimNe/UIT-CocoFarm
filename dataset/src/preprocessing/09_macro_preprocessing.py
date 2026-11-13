import pandas as pd
import numpy as np
import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py

INPUT_DIR = os.path.join(paths.RAW, "macro")
OUTPUT_DIR = os.path.join(paths.INTERIM, "macro")

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def clean_raw_market_data(df):
    df_clean = df.copy()
    if 'index' in df_clean.columns and 'Date' not in df_clean.columns:
        df_clean = df_clean.rename(columns={'index': 'Date'})
    if pd.isna(pd.to_numeric(df_clean.iloc[0]['Close'], errors='coerce')):
        df_clean = df_clean.iloc[1:].reset_index(drop=True)
    # Áp dụng utc=True để đồng bộ với các module khác
    df_clean['Date'] = pd.to_datetime(df_clean['Date'], utc=True)
    numeric_cols = ['Close', 'High', 'Low', 'Open', 'Volume']
    for col in numeric_cols:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    return df_clean.sort_values('Date').reset_index(drop=True)

def detect_acu_anomalies(df, column='Close', threshold=0.03):
    """Chỉ ghi log các phiên nghi lỗi (nhảy > threshold rồi hồi ngược ở phiên sau), KHÔNG sửa giá:
    cờ của phiên t cần giá phiên t+1, nội suy lại phiên t là dùng dữ liệu tương lai."""
    px = df[column]
    diff_prev = px.diff()
    diff_next = px.shift(-1) - px
    pct_prev = diff_prev / px.shift(1)
    pct_next = diff_next / px

    anomaly_mask = ((pct_prev.abs() > threshold) &
                    (pct_next.abs() > threshold) &
                    (diff_prev * diff_next < 0))
    flagged = pd.DatetimeIndex(df['Date'])[anomaly_mask.values]
    print(f"[ACU USD/BRL {column}] {len(flagged)} phiên bị gắn cờ (giữ nguyên giá): "
          + (", ".join(f"{d:%Y-%m-%d}" for d in flagged) or "-"))
    return anomaly_mask

def calculate_financial_features(df):
    df_feat = df.copy()
    df_feat['log_return'] = np.log(df_feat['Close'] / df_feat['Close'].shift(1))
    delta = df_feat['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df_feat['RSI_14'] = 100 - (100 / (1 + rs))
    df_feat['RSI_14'] = df_feat['RSI_14'].fillna(50)
    df_feat['volatility_20d'] = df_feat['log_return'].rolling(window=20).std() * np.sqrt(252)
    return df_feat.dropna()

def resample_market_to_weekly(df, date_col='Date'):
    if date_col in df.columns:
        df = df.set_index(date_col)
    
    # Tích hợp danh sách agg_dict bao gồm cả các Lag Features
    ohlcv_dict = {
        'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 
        'Volume': 'sum', 'RSI_14': 'last', 'volatility_20d': 'mean',
        'Close_lag_1w': 'last', 'Close_lag_1m': 'last', 
        'log_return_lag_1w': 'last', 'volatility_lag_1w': 'last'
    }
    agg_dict = {k: v for k, v in ohlcv_dict.items() if k in df.columns}
    return df.resample('W-MON').agg(agg_dict).dropna().reset_index()

if __name__ == "__main__":
    usd_brl_path = os.path.join(INPUT_DIR, 'usd_brl_exchange.csv')
    if os.path.exists(usd_brl_path):
        print("Đang tiền xử lý Tỷ giá USD/BRL...")
        usd_brl_df = pd.read_csv(usd_brl_path)
        usd_brl_df = clean_raw_market_data(usd_brl_df)
        
        for col in ('Close', 'High', 'Low'):
            detect_acu_anomalies(usd_brl_df, col, 0.03)

        usd_brl_df = calculate_financial_features(usd_brl_df)
        
        # Thêm lag features
        usd_brl_df['Close_lag_1w'] = usd_brl_df['Close'].shift(5)
        usd_brl_df['Close_lag_1m'] = usd_brl_df['Close'].shift(21)
        usd_brl_df['log_return_lag_1w'] = usd_brl_df['log_return'].shift(5)
        usd_brl_df['volatility_lag_1w'] = usd_brl_df['volatility_20d'].shift(5)
        
        usd_brl_weekly = resample_market_to_weekly(usd_brl_df)
        usd_brl_weekly.to_csv(os.path.join(OUTPUT_DIR, 'weekly_usd_brl_clean.csv'), index=False)
        print("-> Đã lưu: weekly_usd_brl_clean.csv")

    cpi_path = os.path.join(INPUT_DIR, 'us_inflation.csv')
    if os.path.exists(cpi_path):
        print("Đang tiền xử lý Lạm phát Mỹ (US CPI)...")
        cpi_df = pd.read_csv(cpi_path)
        
        # Đồng bộ timezone
        cpi_df['Date'] = pd.to_datetime(cpi_df['Date'], utc=True)
        cpi_df = cpi_df.sort_values('Date').reset_index(drop=True)

        # Tính MoM/YoY trên monthly gốc (theo THÁNG LỊCH, không theo vị trí dòng) trước khi ffill ra daily.
        # BLS không công bố CPI 10/2025 (chính phủ đóng cửa): pct_change(12) theo dòng sẽ so với 13 tháng trước
        # suốt 12 tháng sau đó; MoM của 11/2025 là thay đổi 2 tháng -> quy về mức bình quân mỗi tháng.
        cpi = cpi_df.set_index('Date')['US_CPI']
        months = cpi.index.year * 12 + cpi.index.month
        months_gap = pd.Series(months, index=cpi.index).diff()
        cpi_df['CPI_MoM_pct'] = (((cpi / cpi.shift(1)) ** (1 / months_gap) - 1) * 100).values
        cpi_12m_ago = cpi.reindex(cpi.index - pd.DateOffset(months=12)).values
        cpi_df['CPI_YoY_pct'] = (cpi.values / cpi_12m_ago - 1) * 100

        # BLS publishes CPI ~12 days into the following month — shift to actual release date
        cpi_df['Date'] = cpi_df['Date'] + pd.DateOffset(months=1, days=12)

        # Trải phẳng ra daily index rồi ffill cả 3 cột cùng lúc
        start_date = cpi_df['Date'].min()
        end_date = cpi_df['Date'].max()
        daily_index = pd.date_range(start=start_date, end=end_date, freq='D', tz='UTC')

        cpi_df = cpi_df.set_index('Date')
        cpi_df = cpi_df.reindex(daily_index)
        cpi_df[['US_CPI', 'CPI_MoM_pct', 'CPI_YoY_pct']] = \
            cpi_df[['US_CPI', 'CPI_MoM_pct', 'CPI_YoY_pct']].ffill()
        cpi_df = cpi_df.reset_index().rename(columns={'index': 'Date'})
        
        cpi_df.to_csv(os.path.join(OUTPUT_DIR, 'daily_us_inflation_clean.csv'), index=False)
        print("-> Đã lưu: daily_us_inflation_clean.csv")

        # Nén xuống Weekly
        cpi_weekly = cpi_df.set_index('Date').resample('W-MON').last().dropna().reset_index()
        cpi_weekly.to_csv(os.path.join(OUTPUT_DIR, 'weekly_us_inflation_clean.csv'), index=False)
        print("-> Đã lưu: weekly_us_inflation_clean.csv")

    vix_path = os.path.join(INPUT_DIR, 'vix_index.csv')
    if os.path.exists(vix_path):
        print("Đang tiền xử lý VIX...")
        vix = pd.read_csv(vix_path)
        # Drop extra header rows from yfinance multi-index if present
        vix = vix[pd.to_numeric(vix["VIX_Close"], errors="coerce").notna()].copy()
        vix["Date"] = pd.to_datetime(vix["Date"], utc=True)
        vix = vix.sort_values("Date").set_index("Date")
        vix["VIX_Close"] = pd.to_numeric(vix["VIX_Close"], errors="coerce")

        # Weekly: last value of week (Monday-anchored)
        vix_w = vix.resample("W-MON").last()

        # Derived features — simple names so add_prefix("vix_") gives clean column names
        vix_w = vix_w.rename(columns={"VIX_Close": "close"})
        vix_w["log_return"] = np.log(vix_w["close"] / vix_w["close"].shift(1))
        vix_w["ma4"]        = vix_w["close"].rolling(4).mean()
        vix_w["regime"]     = pd.cut(
            vix_w["close"], bins=[0, 15, 25, 999], labels=[0, 1, 2]
        ).astype(float)

        vix_w = vix_w.dropna().reset_index()
        vix_w.to_csv(os.path.join(OUTPUT_DIR, "weekly_vix_clean.csv"), index=False)
        print(f"-> Đã lưu: weekly_vix_clean.csv ({len(vix_w)} rows, cols: {list(vix_w.columns)})")
    else:
        print("[SKIP] Không tìm thấy vix_index.csv — chạy 03_macro_ingestion.py trước.")

    print("Hoàn tất tiền xử lý nhóm Macro!")
