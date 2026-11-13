"""
feature_policy.py — Cột nào được làm đầu vào mô hình (dùng chung cho 00, 13*, 14*, 15*, 22)
==========================================================================================
Ba nhóm cột luôn bị loại khỏi X:

1. Target và mọi cột nhìn tương lai — nhận theo TIỀN TỐ ('target', 'return_future'), nên một cột target
   mới thêm vào 11_data_integration.py không thể lọt vào X dù script nào quên cập nhật danh sách.
2. Mức giá không dừng (Close, SMA_20, BB_upper, currency_adjusted_close, inf_US_CPI, ...): giá test nằm ngoài
   miền giá trị của train (97–100% dòng test cà phê) nên mô hình cây không ngoại suy được. Bản dừng thay thế
   (px_*_gap, bb_pctb, *_norm, *_z_1y, ret_*) do add_stationary_features() tạo. Các cột mức giá vẫn nằm trong
   CSV integrated để tham chiếu và backtest.
3. Cột chẩn đoán dữ liệu (is_acu_flag của 08: phiên nghi lỗi API, đã dời 1 phiên) — để kiểm tra, không phải
   thông tin thị trường.
4. Cột chỉ dùng để chọn dòng đánh giá (eval_exclude của 11, src/expiry_policy.py): nhìn vào khoảng tính nhãn
   [t, t+h] nên chứa thông tin tương lai — tuyệt đối không làm feature.
"""

import pandas as pd

TARGET_PREFIXES = ("target", "return_future")

TARGET_COLS = frozenset({
    "target", "target_binary", "target_soft", "target_reg",
    "target_mc_down", "target_mc_flat", "target_mc_up", "target_multiclass",
    "return_future",
})

LEVEL_COLS = frozenset({
    # Giá hợp đồng USD (thô và đã khử roll) — bản dừng: ret_2w, ret_3m, px_z_1y, momentum_*
    "Close", "High", "Low", "Open", "Volume", "Close_rolladj", "close_lag_1", "close_lag_2",
    # Chỉ báo dạng mức giá (08) — bản dừng: px_*_gap, bb_pctb, bb_width, macd*_norm
    "SMA_20", "SMA_50", "EMA_20", "BB_middle", "BB_upper", "BB_lower", "MACD", "MACD_signal", "MACD_hist",
    # Giá BRL và chỉ báo trên giá BRL (11) — bản dừng: adj_ema_gap, adj_bb_pctb, adj_vol_cv, RSI_adj
    "currency_adjusted_close", "brl_close_rolladj", "BB_upper_adj", "BB_lower_adj", "EMA_adj", "volatility",
    # Tỷ giá USD/BRL và CPI dạng mức — bản dừng: usd_z_1y, usd_log_return*, inf_CPI_MoM_pct, inf_CPI_YoY_pct
    "usd_Close", "usd_Open", "usd_High", "usd_Low", "usd_Close_lag_1w", "usd_Close_lag_1m", "inf_US_CPI",
})

DIAGNOSTIC_COLS = frozenset({"is_acu_flag"})

EVAL_ONLY_COLS = frozenset({"eval_exclude"})


def is_target_like(col: str) -> bool:
    return col.startswith(TARGET_PREFIXES)


def is_level(col: str) -> bool:
    """Mức giá, kể cả bản trễ của nó (vd. lag do 12_lag_analysis.py sinh ra: '{var}_lag_{w}w')."""
    return col in LEVEL_COLS or any(col.startswith(f"{c}_lag_") for c in LEVEL_COLS)


def is_excluded(col: str) -> bool:
    """True nếu cột không bao giờ được làm feature."""
    return (col == "Date" or is_target_like(col) or is_level(col)
            or col in DIAGNOSTIC_COLS or col in EVAL_ONLY_COLS)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Cột số được phép làm feature, giữ nguyên thứ tự trong df."""
    return [c for c in df.columns if not is_excluded(c) and pd.api.types.is_numeric_dtype(df[c])]
