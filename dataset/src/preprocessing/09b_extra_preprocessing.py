import json
import os

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py

INPUT_DIR = os.path.join(paths.RAW, "extra")
OUTPUT_DIR = os.path.join(paths.INTERIM, "extra")
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(os.path.join(paths.CONFIG, "coordinates.json"), "r") as _f:
    _date_range = json.load(_f)["date_range"]
START_DATE = _date_range["start"]
END_DATE = _date_range["end_exclusive"]

US_HOLIDAYS = USFederalHolidayCalendar()
US_BDAY = CustomBusinessDay(calendar=US_HOLIDAYS)

# Tháng giữa của từng mùa ONI (YR trong file = năm của tháng giữa)
ONI_SEASON_MID_MONTH = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
                        "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}


def rolling_zscore(series, window, min_periods):
    mean = series.rolling(window=window, min_periods=min_periods).mean()
    std = series.rolling(window=window, min_periods=min_periods).std()
    return (series - mean) / (std + 1e-8)


def to_calendar_daily(df):
    """Trải dữ liệu (đã gắn NGÀY KHẢ DỤNG) ra lịch ngày UTC rồi ffill — mọi phiên giao dịch đều join được."""
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    daily_index = pd.date_range(START_DATE, END_DATE, freq="D", tz="UTC")
    return df.reindex(df.index.union(daily_index)).ffill().reindex(daily_index)


def build_cross_asset_features(prices, crop):
    """Đặc trưng liên thị trường dạng dừng (log-return, tỷ lệ, z-score).
    Các sàn DXY/Brent/S&P đóng cửa SAU KC (13:30 ET) và ZC (14:20 ET) -> chỉ dùng giá tới phiên t-1."""
    prices = prices.ffill(limit=5)          # lịch nghỉ lễ khác nhau giữa các sàn
    log_p = np.log(prices.where(prices > 0))
    f = pd.DataFrame(index=prices.index)

    for name in ["dxy", "spx"]:
        f[f"xa_{name}_ret_5d"] = log_p[name].diff(5)
        f[f"xa_{name}_ret_21d"] = log_p[name].diff(21)

    # Dầu: return Brent; trước 30/07/2007 (Yahoo chưa có BZ=F) ghép return WTI — chỉ ghép return, không ghép mức giá
    oil_ret = log_p["brent"].diff()
    first_brent = oil_ret.first_valid_index()
    oil_ret = oil_ret.combine_first(log_p["wti"].diff().loc[:first_brent])
    f["xa_oil_ret_5d"] = oil_ret.rolling(5).sum()
    f["xa_oil_ret_21d"] = oil_ret.rolling(21).sum()
    f["xa_dxy_z_1y"] = rolling_zscore(prices["dxy"], 252, 63)

    if crop == "corn":
        # Tỷ lệ giá đậu tương/ngô quyết định nông dân Mỹ gieo trồng cây nào (~2.3-2.5 là cân bằng)
        f["xa_soy_corn_ratio"] = prices["soy"] / prices["corn"]
        f["xa_soy_corn_ratio_z_1y"] = rolling_zscore(f["xa_soy_corn_ratio"], 252, 63)
        f["xa_wheat_corn_ratio"] = prices["wheat"] / prices["corn"]
        f["xa_wheat_corn_ratio_z_1y"] = rolling_zscore(f["xa_wheat_corn_ratio"], 252, 63)
    else:
        f["xa_sugar_ret_5d"] = log_p["sugar"].diff(5)
        f["xa_sugar_ret_21d"] = log_p["sugar"].diff(21)
        f["xa_sugar_z_1y"] = rolling_zscore(prices["sugar"], 252, 63)

    return f.shift(1)


def cot_available_date(report_date):
    """Vị thế chốt thứ Ba, CFTC công bố 15:30 ET thứ Sáu (sau giờ đóng cửa KC/ZC) -> dùng từ phiên kế tiếp.
    Tuần có ngày lễ liên bang: lịch công bố lùi 1 ngày làm việc."""
    week_monday = report_date - pd.Timedelta(days=1)
    release = report_date + pd.Timedelta(days=3)
    if len(US_HOLIDAYS.holidays(week_monday, release)) > 0:
        release = release + US_BDAY
    return release + US_BDAY


def build_cot_features(cot):
    """Vị thế đầu cơ (Noncommercial) và phòng hộ (Commercial) trong báo cáo Legacy, chuẩn hóa theo OI."""
    cot = cot.sort_values("report_date").reset_index(drop=True)
    oi = cot["Open Interest (All)"]
    nc_long, nc_short = cot["Noncommercial Positions-Long (All)"], cot["Noncommercial Positions-Short (All)"]
    cm_long, cm_short = cot["Commercial Positions-Long (All)"], cot["Commercial Positions-Short (All)"]

    f = pd.DataFrame()
    f["cot_nc_net_pct_oi"] = (nc_long - nc_short) / oi
    f["cot_nc_net_z_1y"] = rolling_zscore(f["cot_nc_net_pct_oi"], 52, 13)     # mức "đông đúc" vị thế
    f["cot_nc_net_chg_4w"] = f["cot_nc_net_pct_oi"].diff(4)
    f["cot_nc_long_short_log"] = np.log((nc_long + 1) / (nc_short + 1))
    f["cot_comm_net_pct_oi"] = (cm_long - cm_short) / oi
    f["cot_oi_chg_4w"] = oi / oi.shift(4) - 1
    f["cot_oi_z_1y"] = rolling_zscore(oi, 52, 13)

    f.index = cot["report_date"].map(cot_available_date)
    return f


def build_enso_features(oni):
    """ONI = trung bình trượt 3 tháng của dị thường SST Niño 3.4.
    Mùa kết thúc ở tháng m chỉ được CPC công bố quanh tuần 2 của tháng m+1 -> khả dụng từ ngày 15 tháng m+1."""
    mid_month = pd.to_datetime(pd.DataFrame({"year": oni["YR"],
                                             "month": oni["SEAS"].map(ONI_SEASON_MID_MONTH),
                                             "day": 1}))
    available = mid_month + pd.DateOffset(months=2, days=14)

    f = pd.DataFrame({"enso_oni": oni["ANOM"].values}, index=available)
    f["enso_oni_chg_3m"] = f["enso_oni"].diff(3)
    return f


if __name__ == "__main__":
    print("Đang tiền xử lý dữ liệu bổ sung (liên thị trường, CFTC COT, ENSO)...")

    prices = pd.read_csv(os.path.join(INPUT_DIR, "cross_assets.csv"), parse_dates=["Date"]).set_index("Date")
    oni = pd.read_csv(os.path.join(INPUT_DIR, "enso_oni.csv"))
    enso_daily = to_calendar_daily(build_enso_features(oni))

    for crop in ["coffee", "corn"]:
        cot = pd.read_csv(os.path.join(INPUT_DIR, f"cot_{crop}.csv"), parse_dates=["report_date"])

        extra = pd.concat([
            to_calendar_daily(build_cross_asset_features(prices, crop)),
            to_calendar_daily(build_cot_features(cot)),
            enso_daily,
        ], axis=1)
        extra.index.name = "Date"

        save_path = os.path.join(OUTPUT_DIR, f"daily_extra_{crop}.csv")
        extra.to_csv(save_path)
        first_full = extra.dropna().index.min()
        print(f"-> Đã lưu: daily_extra_{crop}.csv ({extra.shape[1]} cột, đủ dữ liệu từ {first_full:%Y-%m-%d})")

    print("Hoàn tất tiền xử lý dữ liệu bổ sung!")
