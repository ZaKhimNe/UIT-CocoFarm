import yfinance as yf
import pandas as pd
import json
import os
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py

def load_config():
    with open(os.path.join(paths.CONFIG, 'coordinates.json'), 'r') as file:
        return json.load(file)
    
def fetch_market_data(ticker, start_date, end_date, output_name):
    print(f"Đang tải dữ liệu thị trường cho {ticker}...")

    df = yf.download(ticker, start = start_date, end = end_date)

    if df.empty:
        print(f"Lỗi không tìm thấy dữ liệu cho {ticker}")
        return
    
    df.reset_index(inplace=True)

    os.makedirs(os.path.join(paths.RAW, 'market'), exist_ok=True)
    output_path = os.path.join(paths.RAW, "market", f"{output_name}_market.csv")
    df.to_csv(output_path, index=False)

    print(f"Thành công! Đã lưu: {output_path}")

if __name__ == "__main__":
    config = load_config()

    # Khoảng thời gian dùng chung cho mọi nguồn (dataset/config/coordinates.json). Bắt đầu 2003 (BRL=X chỉ có từ
    # 12/2003) để các chỉ báo 50–252 phiên khởi động xong trước khi dataset bắt đầu (~04/2004)
    START_DATE = config['date_range']['start']
    END_DATE = config['date_range']['end_exclusive']

    fetch_market_data(config['commodities']['corn']['ticker'], START_DATE, END_DATE, "corn")
    fetch_market_data(config['commodities']['coffee']['ticker'], START_DATE, END_DATE, "coffee")
