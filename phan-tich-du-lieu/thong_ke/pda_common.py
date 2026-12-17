"""
pda_common.py — Hàm dùng chung cho các notebook phân tích thống kê (phan-tich-du-lieu/thong_ke/).

Nguyên tắc:
  * Chỉ ĐỌC dataset/data/processed/ (theo dataset/src/paths.py); mọi output ghi vào thong_ke/outputs/.
  * Không hard-code kết quả: mọi bảng/hình được tính lại từ CSV mỗi lần chạy.
  * Biến giải thích (X) luôn là biến có sẵn tại thời điểm t theo feature_policy.py của repo;
    return_future / target_* / eval_exclude là thông tin tương lai, chỉ dùng làm biến kết quả hoặc để lọc mẫu.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Đường dẫn ────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "dataset" / "src" / "paths.py").exists())
sys.path.insert(0, str(ROOT / "dataset" / "src"))
import paths  # noqa: E402  (thêm dataset/src/integration vào sys.path)
import feature_policy  # noqa: E402

OUT = HERE / "outputs"
TAB = OUT / "tables"
FIG = OUT / "figures"
for _d in (TAB, FIG):
    _d.mkdir(parents=True, exist_ok=True)

DATASETS = ["coffee_daily", "coffee_weekly", "corn_daily", "corn_weekly"]
CROP_VI = {"coffee": "Cà phê", "corn": "Ngô"}
HORIZON = {"daily": 7, "weekly": 1}           # h trong return_future (README, 11_data_integration.py)
THRESHOLD = {"coffee_daily": 0.025, "coffee_weekly": 0.025, "corn_daily": 0.025, "corn_weekly": 0.015}
SEED = 20261121
SPLIT_TRAIN = 0.70                            # cùng tỷ lệ chia của repo (70/10/20) — dùng cho kiểm tra ổn định

EXPECTED = {   # README (commit 625e2eb) — dùng để đối chiếu, không dùng để tính toán
    "coffee_daily": (5648, 159, 117, "2004-04-30", "2026-10-21"),
    "coffee_weekly": (1167, 142, 101, "2004-06-21", "2026-10-26"),
    "corn_daily": (5655, 163, 121, "2004-04-30", "2026-10-21"),
    "corn_weekly": (1167, 146, 105, "2004-06-21", "2026-10-26"),
}


# ── Đọc dữ liệu ──────────────────────────────────────────────────────────────
def load(name: str) -> pd.DataFrame:
    """Đọc integrated_<name>.csv, kiểm tra cột bắt buộc, thêm cột tiện ích (không sửa dữ liệu gốc)."""
    path = paths.PROCESSED / f"integrated_{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path}. Tải dataset Kaggle và đặt vào dataset/data/processed/.")
    df = pd.read_csv(path).copy()
    need ={"Date", "Close_rolladj", "return_future", "target_binary", "eval_exclude"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"{name}: thiếu cột {miss}")
    df["Date"] = pd.to_datetime(df["Date"], utc=True).dt.tz_localize(None)
    df["eval_exclude"] = df["eval_exclude"].astype(str).str.lower().map({"true": True, "false": False})
    if df["eval_exclude"].isna().any():
        raise ValueError(f"{name}: eval_exclude có giá trị lạ")
    crop, freq = name.split("_")
    df.attrs.update(name=name, crop=crop, freq=freq, h=HORIZON[freq])
    # Biến kết quả (đều là thông tin TƯƠNG LAI so với t)
    extra = pd.DataFrame({"r_pct": df["return_future"] * 100}, index=df.index)
    extra["absr_pct"] = extra["r_pct"].abs()               # độ lớn biến động h kỳ tới, %
    extra["year"] = df["Date"].dt.year
    extra["month"] = df["Date"].dt.month
    out = pd.concat([df, extra], axis=1)
    out.attrs.update(df.attrs)
    return out


def load_all() -> dict[str, pd.DataFrame]:
    return {n: load(n) for n in DATASETS}


def train_cut(df: pd.DataFrame) -> pd.Timestamp:
    """Ngày cuối giai đoạn 'train' 70% đầu (để tính ngưỡng/scale không dùng thông tin về sau)."""
    return df["Date"].iloc[int(len(df) * SPLIT_TRAIN) - 1]


# ── Phân loại biến ───────────────────────────────────────────────────────────
def variable_role(col: str) -> str:
    if col == "Date":
        return "Thời gian"
    if feature_policy.is_target_like(col):
        return "Mục tiêu / tương lai (không dùng làm X)"
    if col in feature_policy.EVAL_ONLY_COLS:
        return "Chỉ dùng lọc mẫu đánh giá (nhìn tương lai)"
    if col in feature_policy.DIAGNOSTIC_COLS:
        return "Chẩn đoán dữ liệu"
    if feature_policy.is_level(col):
        return "Mức giá không dừng (tham chiếu)"
    return "Biến giải thích (có tại t)"


def variable_group(col: str) -> str:
    c = col.lower()
    if c == "date":
        return "Thời gian"
    if c.startswith(("target", "return_future", "eval_exclude")):
        return "Mục tiêu/đánh giá"
    if c.startswith("cal_") or c == "sessions_to_expiry":
        return "Lịch mùa vụ / hợp đồng"
    if c.startswith("cot_"):
        return "Vị thế (CFTC COT)"
    if c.startswith("enso_"):
        return "Khí hậu (ENSO)"
    if c.startswith("xa_"):
        return "Liên thị trường"
    if c.startswith(("usd_", "inf_", "vix_", "inflation_")):
        return "Vĩ mô / tỷ giá / VIX"
    weather_keys = ("temp", "precip", "et0", "vpd", "weekend", "hot_day", "cold_day", "dry_", "frost",
                    "heat_days", "gdd", "water_balance", "tmin")
    if c.startswith(weather_keys) or c in ("dry_day", "dry_spell"):
        return "Thời tiết"
    return "Thị trường (giá/khối lượng/chỉ báo)"


# Bộ biến giải thích được chọn cho phân tích hai/nhiều biến (đều có tại t, đều dạng dừng hoặc tỷ lệ).
# Lý do chọn ghi trong notebook 03. Biến không tồn tại ở một dataset sẽ tự bị bỏ.
SELECTED_X = {
    "Thị trường": ["ret_2w", "ret_3m", "px_z_1y", "volatility_20d", "volume_ratio"],
    "Thời tiết": ["precip_anom_30d", "water_balance_anom_90d", "temp_max_anom_7d",
                  "frost_risk_days_30d", "heat_days_30d"],
    "Vĩ mô": ["usd_log_return_lag_1w", "usd_z_1y", "inf_CPI_YoY_pct", "vix_z_1y"],
    "Vị thế": ["cot_nc_net_z_1y", "cot_nc_net_chg_4w"],
    "Khí hậu": ["enso_oni"],
    "Liên thị trường": ["xa_dxy_ret_21d", "xa_oil_ret_21d"],
}
X_LABEL = {
    "ret_2w": "Lợi suất 2 tuần qua (log)", "ret_3m": "Lợi suất 3 tháng qua (log)",
    "px_z_1y": "Z-score giá trong 1 năm", "volatility_20d": "Biến động 20 phiên qua (năm hóa)",
    "volume_ratio": "Khối lượng / TB 20 kỳ",
    "precip_anom_30d": "Dị thường mưa 30 ngày (mm)", "water_balance_anom_90d": "Dị thường cân bằng nước 90 ngày (mm)",
    "temp_max_anom_7d": "Dị thường nhiệt độ max 7 ngày (°C)", "frost_risk_days_30d": "Số ngày Tmin ≤ 6°C / 30 ngày",
    "heat_days_30d": "Số ngày Tmax ≥ 32°C / 30 ngày",
    "usd_log_return_lag_1w": "Lợi suất USD/BRL tuần trước", "usd_z_1y": "Z-score USD/BRL 1 năm",
    "inf_CPI_YoY_pct": "Lạm phát CPI Mỹ YoY (%)", "vix_z_1y": "Z-score VIX 1 năm",
    "cot_nc_net_z_1y": "Z-score vị thế ròng quỹ đầu cơ (COT)", "cot_nc_net_chg_4w": "Thay đổi vị thế ròng 4 tuần",
    "enso_oni": "Chỉ số ENSO ONI (°C)", "xa_dxy_ret_21d": "Lợi suất chỉ số USD 21 ngày",
    "xa_oil_ret_21d": "Lợi suất dầu 21 ngày",
}


def selected_x(df: pd.DataFrame) -> dict[str, list[str]]:
    return {g: [c for c in cols if c in df.columns] for g, cols in SELECTED_X.items()}


# ── Gom nhóm (đều chỉ dùng thông tin tại hoặc trước t) ───────────────────────
def season_group(df: pd.DataFrame) -> pd.Series:
    """Giai đoạn mùa vụ từ cờ cal_is_* (theo tháng trong dataset/config/coordinates.json)."""
    if df.attrs["crop"] == "coffee":
        g = np.select([df["cal_is_harvest"] == 1, df["cal_is_flowering"] == 1],
                      ["Thu hoạch (T5–T8)", "Ra hoa (T9–T11)"], "Ngoài vụ (T12–T4)")
        order = ["Ngoài vụ (T12–T4)", "Ra hoa (T9–T11)", "Thu hoạch (T5–T8)"]
    else:
        g = np.select([df["cal_is_pollination"] == 1, df["cal_is_planting"] == 1, df["cal_is_harvest"] == 1],
                      ["Thụ phấn (T7)", "Gieo trồng (T4–T5)", "Thu hoạch (T9–T11)"], "Ngoài vụ (T12–T3, T6, T8)")
        order = ["Ngoài vụ (T12–T3, T6, T8)", "Gieo trồng (T4–T5)", "Thụ phấn (T7)", "Thu hoạch (T9–T11)"]
    return pd.Series(pd.Categorical(g, categories=order, ordered=True), index=df.index, name="season")


def expanding_tercile(x: pd.Series, min_periods: int, labels=("Thấp", "Trung bình", "Cao")) -> pd.Series:
    """Tercile theo hạng phần trăm MỞ RỘNG: nhóm tại t chỉ so x_t với x_0..x_t (không nhìn tương lai)."""
    pct = x.expanding(min_periods=min_periods).rank(pct=True)
    g = pd.cut(pct, bins=[0, 1 / 3, 2 / 3, 1.0], labels=list(labels), include_lowest=True)
    return pd.Series(pd.Categorical(g, categories=list(labels), ordered=True), index=x.index)


def fixed_tercile(x: pd.Series, ref_mask: pd.Series, labels=("Thấp", "Trung bình", "Cao")) -> pd.Series:
    """Tercile với ngưỡng cố định tính trên giai đoạn tham chiếu (phân tích độ nhạy)."""
    q1, q2 = x[ref_mask].quantile([1 / 3, 2 / 3])
    g = pd.cut(x, bins=[-np.inf, q1, q2, np.inf], labels=list(labels))
    return pd.Series(pd.Categorical(g, categories=list(labels), ordered=True), index=x.index)


def vol_regime(df: pd.DataFrame) -> pd.Series:
    """Chế độ biến động theo volatility_20d (độ lệch chuẩn 20 phiên của log-return USD đã khử roll, năm hóa).
    Daily: 252 phiên tối thiểu; weekly: 52 tuần tối thiểu trước khi bắt đầu xếp nhóm."""
    mp = 252 if df.attrs["freq"] == "daily" else 52
    return expanding_tercile(df["volatility_20d"], mp).rename("vol_regime")


def need_weight(df: pd.DataFrame) -> pd.DataFrame:
    """Trọng số "tuần cần thiết" của notebook 09 (chỉ dùng thông tin có tại tuần t).
    w × 2 nếu tháng của tuần t thuộc giai đoạn rủi ro mùa vụ (ngô: T7; cà phê: T6–T11),
    w × 2 nếu tuần đang ở chế độ biến động Cao (vol_regime). w ∈ {1, 2, 4}."""
    month = df["Date"].dt.month
    mua_vu = month.between(6, 11) if df.attrs["crop"] == "coffee" else month.eq(7)
    cao = vol_regime(df).astype(str).eq("Cao")
    w = np.where(mua_vu, 2, 1) * np.where(cao, 2, 1)
    return pd.DataFrame({"mua_vu_rui_ro": mua_vu.values, "bien_dong_cao": cao.values, "w": w.astype(float)},
                        index=df.index)


def enso_phase(df: pd.DataFrame, thr: float = 0.5) -> pd.Series:
    """Pha ENSO theo ngưỡng chuẩn NOAA: ONI ≥ +0.5 El Niño, ≤ −0.5 La Niña (enso_oni đã gắn ngày khả dụng)."""
    g = np.select([df["enso_oni"] >= thr, df["enso_oni"] <= -thr], ["El Niño", "La Niña"], "Trung tính")
    return pd.Series(pd.Categorical(g, categories=["La Niña", "Trung tính", "El Niño"], ordered=True),
                     index=df.index, name="enso_phase")


def moisture_group(df: pd.DataFrame) -> pd.Series:
    """Điều kiện ẩm theo water_balance_anom_90d (dị thường mưa − ET0 90 ngày so với khí hậu nền của train)."""
    mp = 252 if df.attrs["freq"] == "daily" else 52
    return expanding_tercile(df["water_balance_anom_90d"], mp, labels=("Khô", "Bình thường", "Ẩm")).rename("moisture")


def period_group(df: pd.DataFrame) -> pd.Series:
    bins = [2003, 2010, 2017, 2026]
    lab = ["2004–2010", "2011–2017", "2018–2026"]
    return pd.Series(pd.Categorical(pd.cut(df["year"], bins=bins, labels=lab), categories=lab, ordered=True),
                     index=df.index, name="period")


# ── Thống kê ─────────────────────────────────────────────────────────────────
def nw_lags(n: int, h: int = 1) -> int:
    """Số lag Newey–West: max(quy tắc 4(n/100)^(2/9), 2h) để bao phủ cửa sổ lợi suất chồng lấn."""
    return int(max(np.floor(4 * (n / 100) ** (2 / 9)), 2 * h))


def describe(x: pd.Series) -> dict:
    x = pd.Series(x).dropna()
    q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
    return dict(n=len(x), mean=x.mean(), sd=x.std(), var=x.var(), min=x.min(), q1=q1, median=med, q3=q3,
                max=x.max(), iqr=q3 - q1, skew=x.skew(), kurt=x.kurt())


def mean_ci_hac(x: pd.Series, lags: int, alpha: float = 0.05):
    """CI của trung bình với sai số chuẩn HAC (hồi quy lên hằng số)."""
    import statsmodels.api as sm
    x = pd.Series(x).dropna().values
    m = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    lo, hi = m.conf_int(alpha)[0]
    return m.params[0], lo, hi


def block_len(n: int, h: int = 1) -> int:
    """Độ dài khối cho block bootstrap: max(n^(1/3), 2h)."""
    return int(max(round(n ** (1 / 3)), 2 * h))


def block_bootstrap_idx(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Chỉ số moving-block bootstrap dạng vòng (circular), giữ cấu trúc phụ thuộc trong từng khối."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, nb)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel() % n
    return idx[:n]


def boot_group_means(y: pd.Series, g: pd.Series, block: int, B: int = 2000, seed: int = SEED,
                     ref: str | None = None) -> pd.DataFrame:
    """Moving-block bootstrap (circular) cho trung bình từng nhóm và chênh lệch so với nhóm tham chiếu.
    Khối được lấy theo thứ tự thời gian và giữ nguyên cặp (y, nhóm) → bảo toàn tự tương quan và mùa vụ cục bộ."""
    d = pd.DataFrame({"y": y.values, "g": g.astype(str).values}).dropna()
    d = d[d["g"] != "nan"].reset_index(drop=True)
    cats = [c for c in (g.cat.categories if hasattr(g, "cat") else sorted(d.g.unique())) if c in set(d.g)]
    ref = ref or cats[0]
    rng = np.random.default_rng(seed)
    n = len(d)
    yv, gv = d["y"].values, d["g"].values
    est = {c: yv[gv == c].mean() for c in cats}
    sims = np.full((B, len(cats)), np.nan)
    for b in range(B):
        idx = block_bootstrap_idx(n, block, rng)
        yb, gb = yv[idx], gv[idx]
        for j, c in enumerate(cats):
            m = gb == c
            if m.any():
                sims[b, j] = yb[m].mean()
    out = []
    jref = cats.index(ref)
    for j, c in enumerate(cats):
        diff = sims[:, j] - sims[:, jref]
        out.append({"nhom": c, "n": int((gv == c).sum()), "mean": est[c],
                    "mean_lo": np.nanpercentile(sims[:, j], 2.5), "mean_hi": np.nanpercentile(sims[:, j], 97.5),
                    "diff_vs_ref": est[c] - est[ref],
                    "diff_lo": np.nanpercentile(diff, 2.5) if c != ref else np.nan,
                    "diff_hi": np.nanpercentile(diff, 97.5) if c != ref else np.nan,
                    "ref": ref})
    return pd.DataFrame(out)


def bh_fdr(p: pd.Series) -> pd.Series:
    from statsmodels.stats.multitest import multipletests
    p = pd.Series(p)
    out = pd.Series(np.nan, index=p.index)
    ok = p.notna()
    if ok.any():
        out[ok] = multipletests(p[ok].values, method="fdr_bh")[1]
    return out


def omega_sq(f_stat: float, k: int, n: int) -> float:
    """ω² từ F của one-way ANOVA (ít thiên lệch hơn η²); cắt về 0 nếu âm."""
    return max(0.0, (k - 1) * (f_stat - 1) / ((k - 1) * (f_stat - 1) + n))


def eta_sq_from_f(f_stat: float, k: int, n: int) -> float:
    return (k - 1) * f_stat / ((k - 1) * f_stat + (n - k))


def epsilon_sq_kw(h_stat: float, n: int) -> float:
    """ε² cho Kruskal–Wallis."""
    return h_stat / ((n ** 2 - 1) / (n + 1))


def cramers_v(table: pd.DataFrame) -> float:
    from scipy.stats import chi2_contingency
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.values.sum()
    r, k = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


# ── Lưu output ───────────────────────────────────────────────────────────────
def save_table(df: pd.DataFrame, name: str, index: bool = False, decimals: int | None = 4) -> Path:
    path = TAB / f"{name}.csv"
    out = df.copy()
    if decimals is not None:
        num = out.select_dtypes("number").columns
        out[num] = out[num].round(decimals)
    out.to_csv(path, index=index)
    return path


def save_fig(fig, name: str) -> Path:
    path = FIG / f"{name}.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    return path


def save_json(obj, name: str) -> Path:
    path = OUT / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return path


def set_style():
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "legend.frameon": False,
    })
    return {"coffee": "#8B5A2B", "corn": "#D4A017", "neutral": "#5B6770", "accent": "#2F6DB5", "bad": "#B5452F"}


SOURCE_NOTE = "Nguồn: Kaggle zakhim/coffee-and-corn-futures-multi-source-dataset; tính toán của nhóm."
