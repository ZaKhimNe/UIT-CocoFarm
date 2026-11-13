"""
expiry_policy.py — Vùng hợp đồng sắp đáo hạn (dùng chung cho 11, 13*, 14–25, 00)
==================================================================================
Yahoo giữ KC=F/ZC=F ở hợp đồng cũ tới ngày giao dịch cuối (LTD), nên các phiên ngay trước LTD là hợp đồng
gần như không ai giao dịch. Nhãn chạm vào các phiên đó không phản ánh giá giao dịch được.

- LTD: đúng hàm last_trading_days() của 08_market_acu_filter.py (không có quy tắc thứ hai).
- Vùng sắp đáo hạn: N phiên trước LTD + chính LTD + phiên ngay sau LTD. N: config/expiry_policy.json.
- eval_exclude (11): True nếu khoảng tính nhãn [t, t+h] chạm một phiên trong vùng, đếm trên lịch phiên daily.
  Cột NHÌN TƯƠNG LAI -> chỉ dùng để chọn dòng đánh giá/val, không bao giờ làm feature (feature_policy loại).
  Train giữ mọi dòng; val/test giữ nguyên ranh giới chia theo chỉ số dòng, chỉ bỏ dòng eval_exclude.
- sessions_to_expiry (11): số phiên từ t tới LTD kế tiếp (0 ở chính LTD). LTD biết trước theo lịch sàn.
"""

import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py
CONFIG_PATH = os.path.join(paths.CONFIG, "expiry_policy.json")

EVAL_COL = "eval_exclude"
FEATURE_COL = "sessions_to_expiry"

_spec = importlib.util.spec_from_file_location(
    "market_acu_filter_08", os.path.join(paths.PREPROCESSING_SRC, "08_market_acu_filter.py"))
_m08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m08)
last_trading_days = _m08.last_trading_days


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def near_expiry_sessions(crop: str) -> int:
    return int(load_config()["near_expiry_sessions"][crop])


def crop_of(tag: str) -> str:
    """'integrated_coffee_daily' / 'coffee_weekly' -> 'coffee'."""
    return "coffee" if "coffee" in tag else "corn"


def to_naive(dates) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True))
    return idx.tz_convert(None).normalize()


def extend_calendar(sessions: pd.DatetimeIndex, n_days: int = 120) -> pd.DatetimeIndex:
    """Lịch phiên dự kiến sau ngày cuối của dữ liệu (ngày thường trừ ngày nghỉ liên bang Mỹ mà CBOT/ICE cũng
    đóng cửa) — chỉ để last_trading_days() xác định LTD của hợp đồng đang chạy ở cuối dữ liệu."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    start = sessions.max() + pd.Timedelta(days=1)
    end = start + pd.Timedelta(days=n_days * 7 // 5 + 14)
    rules = [r for r in USFederalHolidayCalendar.rules if r.name not in ("Columbus Day", "Veterans Day")]
    cal = USFederalHolidayCalendar(rules=rules)
    future = pd.bdate_range(start, end, freq="C", holidays=cal.holidays(start, end))
    return sessions.append(future)


def ltd_positions(sessions: pd.DatetimeIndex, crop: str) -> np.ndarray:
    """Vị trí LTD trên lịch phiên (bỏ vị trí 0, giống roll_session_mask của 08)."""
    pos = sessions.get_indexer(last_trading_days(sessions, crop))
    return np.sort(pos[pos > 0])


def near_expiry_mask(sessions: pd.DatetimeIndex, crop: str, n: int | None = None) -> np.ndarray:
    """True ở phiên nằm trong [LTD - N, LTD + 1]."""
    n = near_expiry_sessions(crop) if n is None else n
    near = np.zeros(len(sessions), dtype=bool)
    for L in ltd_positions(sessions, crop):
        near[max(0, L - n):min(len(sessions), L + 2)] = True
    return near


def _last_session_pos(sessions: pd.DatetimeIndex, dates: pd.DatetimeIndex) -> np.ndarray:
    """Vị trí phiên cuối cùng <= date (dòng weekly ghi ngày thứ Hai; thứ Hai nghỉ -> phiên thứ Sáu trước đó)."""
    return np.searchsorted(sessions.values, dates.values, side="right") - 1


def eval_exclude(row_dates, end_dates, session_dates, crop: str) -> np.ndarray:
    """row_dates: ngày của dòng t; end_dates: ngày của dòng t+h (NaT nếu không có -> chỉ xét phiên t).
    True nếu bất kỳ phiên nào từ phiên của t tới phiên của t+h (gồm cả hai đầu) thuộc vùng sắp đáo hạn."""
    sessions = to_naive(session_dates)
    near = near_expiry_mask(sessions, crop)
    start = to_naive(row_dates)
    end = pd.DatetimeIndex(pd.to_datetime(end_dates, utc=True)).tz_convert(None).normalize()
    lo = _last_session_pos(sessions, start)
    hi = np.where(end.isna(), lo, _last_session_pos(sessions, end.fillna(start[0])))
    lo = np.clip(lo, 0, None)
    csum = np.concatenate([[0], np.cumsum(near)])
    return (csum[hi + 1] - csum[lo]) > 0


def sessions_to_expiry(row_dates, session_dates, crop: str) -> np.ndarray:
    """Số phiên từ t (phiên cuối <= ngày của dòng) tới LTD kế tiếp >= t. Lịch được nối thêm phiên dự kiến
    để dòng cuối dữ liệu (sau LTD cuối cùng đã biết trong dữ liệu) vẫn có LTD kế tiếp."""
    sessions = extend_calendar(to_naive(session_dates))
    ltd = ltd_positions(sessions, crop)
    pos = np.clip(_last_session_pos(sessions, to_naive(row_dates)), 0, None)
    k = np.searchsorted(ltd, pos, side="left")
    if (k >= len(ltd)).any():
        raise ValueError("sessions_to_expiry: không tìm thấy LTD kế tiếp cho một số dòng")
    return (ltd[k] - pos).astype(int)


# ── Dùng ở bước modeling ────────────────────────────────────────────────────

def eval_keep(df: pd.DataFrame) -> np.ndarray:
    """Mask dòng được dùng để đánh giá (val/test). Thiếu cột -> lỗi, không lặng lẽ dùng mọi dòng."""
    if EVAL_COL not in df.columns:
        raise KeyError(f"{EVAL_COL} không có trong dữ liệu — chạy lại 11_data_integration.py")
    return ~df[EVAL_COL].astype(str).str.lower().isin(["true", "1", "1.0"]).values


def filter_eval(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ dòng eval_exclude (chỉ gọi cho val/test, sau khi đã chia theo chỉ số dòng)."""
    return df.loc[eval_keep(df)]


def eval_keep_dates(tag: str) -> pd.DatetimeIndex:
    """Ngày (UTC) được giữ để đánh giá của dataset tag ('integrated_coffee_daily' hoặc 'coffee_daily')."""
    name = tag if tag.startswith("integrated_") else f"integrated_{tag}"
    df = pd.read_csv(os.path.join(paths.PROCESSED, f"{name}.csv"),
                     usecols=["Date", EVAL_COL])
    df["Date"] = pd.to_datetime(df["Date"], utc=True)
    return pd.DatetimeIndex(df.loc[eval_keep(df), "Date"])


def eval_keep_for_dates(tag: str, dates) -> np.ndarray:
    """Mask giữ/bỏ cho danh sách ngày bất kỳ (vd. cột Date của file dự đoán)."""
    keep = eval_keep_dates(tag)
    return pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).isin(keep)
