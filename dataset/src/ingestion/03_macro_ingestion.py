import yfinance as yf
import pandas as pd
import os
import requests
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py

def fetch_exchange_rate(ticker, start_date, end_date, output_name):
    print(f"Đang tải tỷ giá {ticker}...")
    df = yf.download(ticker, start=start_date, end=end_date)
    if not df.empty:
        df.reset_index(inplace=True)
        os.makedirs(os.path.join(paths.RAW, 'macro'), exist_ok=True)
        df.to_csv(os.path.join(paths.RAW, "macro", f"{output_name}_exchange.csv"), index=False)
        print(f"-> Đã lưu tỷ giá {output_name}")
    else:
        print(f"Lỗi: Không tải được tỷ giá {ticker}")

def fetch_inflation_bls(start_year, end_year):
    print("Đang tải dữ liệu lạm phát (CPI) từ nguồn gốc (BLS - Mỹ)...")
    
    headers = {'Content-type': 'application/json'}
    records = []

    # FIX: BLS API không có key chỉ trả tối đa 10 năm/request — trước đây xin 2010–2026
    # nhưng chỉ nhận về 2010–2019, CPI bị "đóng băng" ở 12/2019 suốt val/test. Chia thành từng khúc 10 năm.
    for chunk_start in range(start_year, end_year + 1, 10):
        chunk_end = min(chunk_start + 9, end_year)
        data = json.dumps({
            "seriesid": ['CUUR0000SA0'],
            "startyear": str(chunk_start),
            "endyear": str(chunk_end)
        })

        try:
            response = requests.post('https://api.bls.gov/publicAPI/v2/timeseries/data/', data=data, headers=headers, timeout=15)
            response.raise_for_status()
            json_data = json.loads(response.text)
        except Exception as e:
            print(f"Lỗi khi tải dữ liệu BLS ({chunk_start}-{chunk_end}): {e}")
            return

        if json_data['status'] != 'REQUEST_SUCCEEDED':
            print(f"Lỗi từ máy chủ BLS ({chunk_start}-{chunk_end}): {json_data.get('message', 'Không rõ')}")
            return

        for series in json_data['Results']['series']:
            for item in series['data']:
                year = item['year']
                period = item['period']
                value = item['value']

                if period != 'M13':
                    month = period.replace('M', '')
                    date_str = f"{year}-{month}-01"

                    # XỬ LÝ LỖI DỮ LIỆU BẨN TẠI ĐÂY
                    try:
                        # Cố gắng ép thành số
                        numeric_value = float(value)
                        records.append({'Date': date_str, 'US_CPI': numeric_value})
                    except ValueError:
                        # Nếu ép kiểu thất bại (do chứa dấu '-'), in ra thông báo và bỏ qua tháng đó
                        print(f"  -> Bỏ qua dữ liệu tháng {month}/{year} vì chưa có số liệu chính thức (giá trị: '{value}')")

    cpi_df = pd.DataFrame(records)
    cpi_df['Date'] = pd.to_datetime(cpi_df['Date'])
    cpi_df = cpi_df.drop_duplicates('Date').sort_values('Date').reset_index(drop=True)

    os.makedirs(os.path.join(paths.RAW, 'macro'), exist_ok=True)
    cpi_df.to_csv(os.path.join(paths.RAW, "macro", "us_inflation.csv"), index=False)
    print(f"-> Đã lưu dữ liệu lạm phát: {len(cpi_df)} tháng "
          f"({cpi_df['Date'].min():%Y-%m} -> {cpi_df['Date'].max():%Y-%m}) (Dữ liệu thật 100% từ Cục Thống kê Mỹ)")

def fetch_vix(start_date, end_date):
    print("Đang tải VIX (CBOE Volatility Index ^VIX)...")
    vix_raw = yf.download("^VIX", start=start_date, end=end_date, auto_adjust=True)
    if not vix_raw.empty:
        # Extract Close column — handles both flat and MultiIndex column structures
        if isinstance(vix_raw.columns, pd.MultiIndex):
            close_col = next(c for c in vix_raw.columns if c[0] == "Close")
            close_vals = vix_raw[close_col].values
        else:
            close_vals = vix_raw["Close"].values
        out = pd.DataFrame({"Date": vix_raw.index, "VIX_Close": close_vals})
        os.makedirs(os.path.join(paths.RAW, "macro"), exist_ok=True)
        out.to_csv(os.path.join(paths.RAW, "macro", "vix_index.csv"), index=False)
        print(f"-> Đã lưu VIX: {len(out)} rows → data/raw/macro/vix_index.csv")
    else:
        print("Lỗi: Không tải được VIX (^VIX)")


if __name__ == "__main__":
    with open(os.path.join(paths.CONFIG, 'coordinates.json'), 'r') as file:
        date_range = json.load(file)['date_range']
    START_DATE = date_range['start']
    END_DATE = date_range['end_exclusive']

    # API của BLS yêu cầu định dạng năm riêng biệt
    # Lấy sớm 1 năm để CPI_YoY_pct có giá trị ngay từ năm bắt đầu — YoY cần 12 tháng lịch sử,
    # thiếu năm này thì toàn bộ dataset bị dropna() cắt mất ~1 năm đầu
    START_YEAR = pd.Timestamp(START_DATE).year - 1
    END_YEAR = pd.Timestamp(END_DATE).year

    # Lấy tỷ giá
    fetch_exchange_rate("BRL=X", START_DATE, END_DATE, "usd_brl")

    # Lấy lạm phát bằng API công khai của BLS
    fetch_inflation_bls(START_YEAR, END_YEAR)

    # Lấy VIX — market fear gauge (macro context cho corn)
    fetch_vix(START_DATE, END_DATE)