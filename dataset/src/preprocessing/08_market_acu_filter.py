import pandas as pd
import numpy as np
import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py

INPUT_DIR = os.path.join(paths.RAW, "market") 
OUTPUT_DIR = os.path.join(paths.INTERIM, "market")

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

coffee_input        = os.path.join(INPUT_DIR,  'coffee_market.csv')
coffee_daily_output = os.path.join(OUTPUT_DIR, 'daily_coffee_clean.csv')
coffee_output       = os.path.join(OUTPUT_DIR, 'weekly_coffee_clean.csv')

corn_input        = os.path.join(INPUT_DIR,  'corn_market.csv')
corn_daily_output = os.path.join(OUTPUT_DIR, 'daily_corn_clean.csv')
corn_output       = os.path.join(OUTPUT_DIR, 'weekly_corn_clean.csv')

def clean_raw_market_data(df):
    df_clean = df.copy()
    # yfinance mới xuất cột tên 'index' thay vì 'Date'
    if 'index' in df_clean.columns and 'Date' not in df_clean.columns:
        df_clean = df_clean.rename(columns={'index': 'Date'})
    if pd.isna(pd.to_numeric(df_clean.iloc[0]['Close'], errors='coerce')):
        df_clean = df_clean.iloc[1:].reset_index(drop=True)
    # Áp dụng utc=True để đồng bộ timezone
    df_clean['Date'] = pd.to_datetime(df_clean['Date'], utc=True)
    numeric_cols = ['Close', 'High', 'Low', 'Open', 'Volume']
    for col in numeric_cols:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
    return df_clean.sort_values('Date').reset_index(drop=True)

def detect_acu_anomalies(df, column='Close', threshold=0.05, skip_mask=None):
    """Phát hiện điểm nghi lỗi API/flash crash: giá nhảy > threshold rồi hồi ngược > threshold ở phiên sau.
    Chỉ ghi log, KHÔNG sửa giá — cờ của phiên t cần giá phiên t+1, nên nội suy lại giá phiên t là dùng
    dữ liệu tương lai. Trả về mask theo phiên t (add_acu_flag dời 1 phiên trước khi ghi vào dữ liệu).
    skip_mask: phiên chuyển hợp đồng — bước nhảy lúc roll là có thật, không gắn cờ."""
    px = df[column]
    diff_prev = px.diff()
    diff_next = px.shift(-1) - px

    pct_prev = diff_prev / px.shift(1)
    pct_next = diff_next / px

    anomaly_mask = (
        (pct_prev.abs() > threshold) &
        (pct_next.abs() > threshold) &
        (diff_prev * diff_next < 0)
    )
    if skip_mask is not None:
        anomaly_mask &= ~skip_mask

    flagged = pd.DatetimeIndex(df['Date'])[anomaly_mask.values]
    print(f"[ACU {column}] {len(flagged)} phiên bị gắn cờ (giữ nguyên giá): "
          + (", ".join(f"{d:%Y-%m-%d}" for d in flagged) or "-"))
    return anomaly_mask

def add_acu_flag(df, threshold, skip_mask=None):
    """is_acu_flag = 1 ở dòng t+1 nếu phiên t bị gắn cờ ở Close, High hoặc Low: phải thấy giá phiên t+1
    mới biết. Cột chẩn đoán, feature_policy loại khỏi đầu vào mô hình."""
    flag = pd.Series(False, index=df.index)
    for column in ('Close', 'High', 'Low'):
        flag |= detect_acu_anomalies(df, column, threshold, skip_mask)
    df = df.copy()
    df['is_acu_flag'] = flag.shift(1, fill_value=False).astype(int)
    return df

# Tháng hợp đồng H K N U Z — chung cho cà phê (ICE KC) và ngô (CBOT ZC)
CONTRACT_MONTHS = [3, 5, 7, 9, 12]

def last_trading_days(dates, crop):
    """Ngày giao dịch cuối (LTD) của từng hợp đồng, đếm trên chính lịch phiên của dữ liệu (đã loại ngày nghỉ sàn).
    ZC (CBOT): phiên cuối trước ngày 15 của tháng hợp đồng.
    KC (ICE):  1 phiên trước Last Notice Day = 8 phiên trước phiên cuối của tháng hợp đồng.
    Bỏ qua tháng chưa kết thúc trong dữ liệu (chưa chắc chắn LTD)."""
    ltds = []
    for year in range(dates.year.min(), dates.year.max() + 1):
        for month in CONTRACT_MONTHS:
            in_month = dates[(dates.year == year) & (dates.month == month)]
            if crop == 'corn':
                before_15 = in_month[in_month.day < 15]
                if len(before_15) > 0 and dates.max() >= pd.Timestamp(year, month, 15):
                    ltds.append(before_15.max())
            else:
                month_end = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
                if len(in_month) > 8 and dates.max() > month_end:
                    ltds.append(in_month[-9])
    return pd.DatetimeIndex(ltds)

def roll_session_mask(df, crop):
    """Phiên Yahoo chuyển hợp đồng: KC=F/ZC=F giữ hợp đồng sắp đáo hạn tới LTD rồi chuyển sang hợp đồng kế
    ở phiên LTD hoặc LTD+1 (giá đổi ở LTD+1 trong 102/132 lần roll của ZC=F 2000–2026) -> đánh dấu cả hai."""
    dates = pd.DatetimeIndex(df['Date']).tz_convert(None).normalize()
    ltd_pos = dates.get_indexer(last_trading_days(dates, crop))
    roll_pos = np.concatenate([ltd_pos, ltd_pos + 1])
    roll_pos = roll_pos[(roll_pos > 0) & (roll_pos < len(df))]
    is_roll = np.zeros(len(df), dtype=bool)
    is_roll[roll_pos] = True
    return pd.Series(is_roll, index=df.index)

def add_roll_adjusted_close(df, is_roll):
    """Chuỗi giá USD đã khử bước nhảy roll (forward-adjusted: chỉ dùng thông tin tới phiên t).
    Gap qua đêm Close[t-1] -> Open[t] ở phiên roll chứa chênh lệch giá giữa 2 kỳ hạn (vd. ZC=F 15/07/2013:
    gap -25.7%, trong phiên chỉ -1.2%) -> ở các phiên đó chỉ giữ return trong phiên.
    Yahoo không còn giữ giá các hợp đồng đã hết hạn nên không thể tính chênh lệch chính xác."""
    df = df.copy()
    dates = pd.DatetimeIndex(df['Date']).tz_convert(None).normalize()

    ret = np.log(df['Close'] / df['Close'].shift(1))
    intraday = np.log(df['Close'] / df['Open']).where(df['Open'] > 0, 0.0)
    ret_adj = ret.where(~is_roll, intraday).fillna(0.0)

    df['is_roll_day'] = is_roll.astype(int)
    df['Close_rolladj'] = df['Close'].iloc[0] * np.exp(ret_adj.cumsum())

    # df có RangeIndex sau clean_raw_market_data -> nhãn index = vị trí trong dates
    removed = (ret - ret_adj)[is_roll]
    gap = np.log(df['Open'] / df['Close'].shift(1))
    top_removed = removed.abs().nlargest(3).index
    top_missed = gap[~is_roll].abs().nlargest(3).index
    print(f"[Roll] {int(is_roll.sum())} phiên chuyển hợp đồng, tổng log-return đã khử "
          f"{removed.sum():+.3f}; lớn nhất: " + ", ".join(f"{dates[i]:%Y-%m-%d} {removed[i]:+.3f}" for i in top_removed))
    print("[Roll] Gap qua đêm lớn nhất NGOÀI phiên roll (kiểm tra bỏ sót): "
          + ", ".join(f"{dates[i]:%Y-%m-%d} {gap[i]:+.3f}" for i in top_missed))
    return df

def calculate_financial_features(df, price_col='Close_rolladj'):
    """Chỉ báo kỹ thuật tính trên chuỗi đã khử roll — trên Close thô, bước nhảy -25% lúc roll hiện thành
    tín hiệu giả trong momentum/RSI/BB suốt 20–50 phiên sau đó. Close/Open/High/Low giữ nguyên giá giao dịch."""
    df_feat = df.copy()
    px = df_feat[price_col]

    df_feat['log_return'] = np.log(px / px.shift(1))
    
    delta = px.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df_feat['RSI_14'] = 100 - (100 / (1 + rs))
    df_feat['volatility_20d'] = df_feat['log_return'].rolling(window=20).std() * np.sqrt(252)

    # Thêm Moving Averages
    df_feat['SMA_20'] = px.rolling(window=20).mean()
    df_feat['SMA_50'] = px.rolling(window=50).mean()
    df_feat['EMA_20'] = px.ewm(span=20).mean()

    # Bollinger Bands
    df_feat['BB_middle'] = df_feat['SMA_20']
    df_feat['BB_upper'] = df_feat['BB_middle'] + 2 * px.rolling(window=20).std()
    df_feat['BB_lower'] = df_feat['BB_middle'] - 2 * px.rolling(window=20).std()
    
    # MACD
    ema_12 = px.ewm(span=12).mean()
    ema_26 = px.ewm(span=26).mean()
    df_feat['MACD'] = ema_12 - ema_26
    df_feat['MACD_signal'] = df_feat['MACD'].ewm(span=9).mean()
    df_feat['MACD_hist'] = df_feat['MACD'] - df_feat['MACD_signal']
    
    # Momentum
    df_feat['momentum_1w'] = px / px.shift(5) - 1
    df_feat['momentum_1m'] = px / px.shift(21) - 1
    
    return df_feat.dropna()

def resample_market_to_weekly(df, date_col='Date'):
    if date_col in df.columns:
        # Đồng bộ timezone tại bước resample
        df[date_col] = pd.to_datetime(df[date_col], utc=True) 
        df = df.set_index(date_col)
        
    ohlcv_dict = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Close_rolladj': 'last',
        'is_roll_day': 'max',
        'is_acu_flag': 'max',
        'Volume': 'sum',
        'RSI_14': 'last',         
        'volatility_20d': 'mean',
        'SMA_20': 'last',
        'SMA_50': 'last',
        'EMA_20': 'last',
        'BB_middle': 'last',
        'BB_upper': 'last',
        'BB_lower': 'last',
        'MACD': 'last',
        'MACD_signal': 'last',
        'MACD_hist': 'last',
        'momentum_1w': 'last',
        'momentum_1m': 'last'
    }
    
    agg_dict = {k: v for k, v in ohlcv_dict.items() if k in df.columns}
    
    weekly_df = df.resample('W-MON').agg(agg_dict).dropna()
    
    return weekly_df.reset_index()

if __name__ == "__main__":
    # === CHẠY THỬ PIPELINE ===
    print("Đang xử lý dữ liệu Cà Phê...")
    if os.path.exists(coffee_input):
        coffee_df = pd.read_csv(coffee_input)
        coffee_df = clean_raw_market_data(coffee_df)
        kc_roll = roll_session_mask(coffee_df, 'coffee')
        coffee_df = add_acu_flag(coffee_df, 0.06, skip_mask=kc_roll)
        coffee_df = add_roll_adjusted_close(coffee_df, kc_roll)
        coffee_df_feat = calculate_financial_features(coffee_df)
        coffee_df_feat.to_csv(coffee_daily_output, index=False)
        coffee_weekly = resample_market_to_weekly(coffee_df_feat)
        coffee_weekly.to_csv(coffee_output, index=False)
        print(f"-> Hoàn tất! Đã lưu daily: {coffee_daily_output}, weekly: {coffee_output}")
    else:
        print(f"Không tìm thấy file: {coffee_input}")

    print("\nĐang xử lý dữ liệu Bắp (Ngô)...")
    if os.path.exists(corn_input):
        corn_df = pd.read_csv(corn_input)
        corn_df = clean_raw_market_data(corn_df)
        zc_roll = roll_session_mask(corn_df, 'corn')
        corn_df = add_acu_flag(corn_df, 0.05, skip_mask=zc_roll)
        corn_df = add_roll_adjusted_close(corn_df, zc_roll)
        corn_df_feat = calculate_financial_features(corn_df)
        corn_df_feat.to_csv(corn_daily_output, index=False)
        corn_weekly = resample_market_to_weekly(corn_df_feat)
        corn_weekly.to_csv(corn_output, index=False)
        print(f"-> Hoàn tất! Đã lưu daily: {corn_daily_output}, weekly: {corn_output}")
    else:
        print(f"Không tìm thấy file: {corn_input}")
