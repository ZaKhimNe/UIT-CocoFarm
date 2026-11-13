import io
import json
import os
import zipfile

import pandas as pd
import requests
import yfinance as yf
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py

OUTPUT_DIR = os.path.join(paths.RAW, "extra")
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0"}   # NOAA/CFTC chặn user-agent mặc định của requests

# Tài sản liên thị trường — tên ngắn dùng làm tên cột trong cross_assets.csv
CROSS_ASSETS = {
    "dxy":   "DX-Y.NYB",  # Chỉ số USD — giá hàng hóa định giá bằng USD đi ngược chiều USD
    "brent": "BZ=F",      # Dầu Brent — Yahoo chỉ có từ 30/07/2007
    "wti":   "CL=F",      # Dầu WTI — chỉ dùng return TRƯỚC khi có Brent (WTI âm giá 20/04/2020 làm log-return vỡ)
    "spx":   "^GSPC",     # S&P 500 — khẩu vị rủi ro chung
    "corn":  "ZC=F",      # Ngô — mẫu số cho các tỷ lệ cạnh tranh bên dưới
    "soy":   "ZS=F",      # Đậu tương — cạnh tranh diện tích gieo trồng với ngô
    "wheat": "ZW=F",      # Lúa mì — thay thế ngô trong thức ăn chăn nuôi
    "sugar": "SB=F",      # Đường — hàng mềm Brazil, cùng chịu tác động BRL và thời tiết như cà phê
}

# CFTC Contract Market Code — báo cáo Legacy (Futures Only). Không dùng bản Disaggregated (Managed Money)
# vì nó chỉ có từ 13/06/2006; Legacy có từ 1986 nên định nghĩa vị thế nhất quán trên toàn bộ 2003–2026
COT_CODES = {"coffee": "083731", "corn": "002602"}
COT_COLS = [
    "Market and Exchange Names", "As of Date in Form YYYY-MM-DD", "CFTC Contract Market Code",
    "Open Interest (All)",
    "Noncommercial Positions-Long (All)", "Noncommercial Positions-Short (All)",   # đầu cơ (quỹ, CTA)
    "Noncommercial Positions-Spreading (All)",
    "Commercial Positions-Long (All)", "Commercial Positions-Short (All)",         # phòng hộ (sản xuất/thương nhân/swap)
    "Nonreportable Positions-Long (All)", "Nonreportable Positions-Short (All)",   # nhà đầu tư nhỏ
]


def fetch_cross_assets(start_date, end_date):
    print("Đang tải giá đóng cửa các tài sản liên thị trường (yfinance)...")
    closes = {}
    for name, ticker in CROSS_ASSETS.items():
        df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, progress=False)
        if df.empty:
            print(f"  -> Lỗi: không tải được {ticker}")
            continue
        close = df["Close"]
        if isinstance(close, pd.DataFrame):   # yfinance trả MultiIndex columns khi tải 1 ticker
            close = close.iloc[:, 0]
        closes[name] = close
        print(f"  -> {ticker:9s} ({name}): {close.notna().sum()} phiên "
              f"{close.index.min():%Y-%m-%d} -> {close.index.max():%Y-%m-%d}")

    out = pd.DataFrame(closes)
    out.index.name = "Date"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out.to_csv(f"{OUTPUT_DIR}/cross_assets.csv")
    print(f"-> Đã lưu: {OUTPUT_DIR}/cross_assets.csv")


def fetch_cot(start_year, end_year):
    print("Đang tải báo cáo CFTC Commitments of Traders (Legacy, Futures Only)...")
    files = ["deacot1986_2016.zip"] + [f"deacot{y}.zip" for y in range(2017, end_year + 1)]

    parts = []
    for file_name in files:
        url = f"https://www.cftc.gov/files/dea/history/{file_name}"
        try:
            response = requests.get(url, headers=HTTP_HEADERS, timeout=180)
            response.raise_for_status()
        except Exception as e:
            print(f"  -> Lỗi khi tải {file_name}: {e}")
            return

        # Đọc thẳng từ zip trong bộ nhớ, chỉ giữ coffee + corn (tên cột gốc có khoảng trắng thừa)
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            with z.open(z.namelist()[0]) as fh:
                df = pd.read_csv(fh, usecols=lambda c: c.strip() in COT_COLS, encoding="latin-1",
                                 low_memory=False, dtype=str)
        df.columns = [c.strip() for c in df.columns]
        df["CFTC Contract Market Code"] = df["CFTC Contract Market Code"].str.strip()
        df = df[df["CFTC Contract Market Code"].isin(COT_CODES.values())]
        parts.append(df)
        print(f"  -> {file_name}: {len(df)} báo cáo coffee/corn")

    cot = pd.concat(parts, ignore_index=True)
    cot = cot.rename(columns={"As of Date in Form YYYY-MM-DD": "report_date"})
    cot["report_date"] = pd.to_datetime(cot["report_date"])
    num_cols = [c for c in COT_COLS if "Positions" in c or "Interest" in c]
    cot[num_cols] = cot[num_cols].apply(lambda col: pd.to_numeric(col.str.replace(",", ""), errors="coerce"))
    cot = cot[cot["report_date"].dt.year.between(start_year, end_year)]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for crop, code in COT_CODES.items():
        sub = (cot[cot["CFTC Contract Market Code"] == code]
               .drop_duplicates("report_date", keep="last")
               .sort_values("report_date"))
        sub.to_csv(f"{OUTPUT_DIR}/cot_{crop}.csv", index=False)
        print(f"-> Đã lưu: {OUTPUT_DIR}/cot_{crop}.csv ({len(sub)} tuần, "
              f"{sub['report_date'].min():%Y-%m-%d} -> {sub['report_date'].max():%Y-%m-%d})")


def fetch_enso_oni():
    print("Đang tải chỉ số ENSO ONI (NOAA CPC)...")
    try:
        response = requests.get("https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt",
                                headers=HTTP_HEADERS, timeout=60)
        response.raise_for_status()
    except Exception as e:
        print(f"  -> Lỗi khi tải ONI: {e}")
        return

    # Cột: SEAS (mùa 3 tháng, vd. DJF), YR (năm của tháng giữa), TOTAL (SST °C), ANOM (dị thường °C)
    oni = pd.read_csv(io.StringIO(response.text), sep=r"\s+")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    oni.to_csv(f"{OUTPUT_DIR}/enso_oni.csv", index=False)
    print(f"-> Đã lưu: {OUTPUT_DIR}/enso_oni.csv ({len(oni)} mùa, "
          f"{oni['SEAS'].iloc[0]} {oni['YR'].iloc[0]} -> {oni['SEAS'].iloc[-1]} {oni['YR'].iloc[-1]})")


if __name__ == "__main__":
    with open(os.path.join(paths.CONFIG, "coordinates.json"), "r") as file:
        date_range = json.load(file)["date_range"]
    START_DATE = date_range["start"]
    END_DATE = date_range["end_exclusive"]

    fetch_cross_assets(START_DATE, END_DATE)
    fetch_cot(pd.Timestamp(START_DATE).year, pd.Timestamp(END_DATE).year)
    fetch_enso_oni()
