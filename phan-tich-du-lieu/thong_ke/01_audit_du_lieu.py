# %% [markdown]
# # 01 — Audit dữ liệu (GitHub × Kaggle)
#
# **Mục đích:** xác nhận dữ liệu thực tế trước mọi phân tích: phiên bản, kích thước, kiểu dữ liệu, thiếu/trùng,
# tính liên tục thời gian, công thức biến mục tiêu, vai trò từng biến (biến giải thích / mục tiêu / chỉ để lọc),
# rủi ro rò rỉ và các đặc điểm chuỗi thời gian quyết định phương pháp ở các notebook sau.
#
# Dữ liệu: 4 file `integrated_*.csv` tải từ Kaggle, đặt tại `dataset/data/processed/` (đúng vị trí README quy định).
# Notebook chỉ đọc dữ liệu; mọi output ghi vào `phan-tich-du-lieu/thong_ke/outputs/`.

# %%
import hashlib, platform, subprocess, sys
from pathlib import Path
here = Path.cwd().resolve()
sys.path.insert(0, str(next(p for p in [here, *here.parents, here / "phan-tich-du-lieu" / "thong_ke"]
                            if (p / "pda_common.py").exists())))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import scipy, statsmodels
from statsmodels.tsa.stattools import acf, adfuller, kpss
import pda_common as pc

COL = pc.set_style()
pd.set_option("display.width", 200, "display.max_columns", 30)
data = pc.load_all()

# %% [markdown]
# ## 1. Phiên bản dữ liệu và mã nguồn

# %%
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

try:
    commit = subprocess.run(["git", "-C", str(pc.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
except Exception:
    commit = "không xác định"
version = {
    "git_commit": commit or "không xác định",
    "kaggle_dataset": "zakhim/coffee-and-corn-futures-multi-source-dataset (file do người dùng tải về; số Version chưa được cung cấp)",
    "files_sha256": {n: sha256(pc.paths.PROCESSED / f"integrated_{n}.csv") for n in pc.DATASETS},
    "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
    "scipy": scipy.__version__, "statsmodels": statsmodels.__version__,
}
pc.save_json(version, "version_info")
version

# %% [markdown]
# ## 2. Kích thước, thời gian, chất lượng cơ bản — đối chiếu README

# %%
rows = []
for n, df in data.items():
    exp = pc.EXPECTED[n]
    raw = pd.read_csv(pc.paths.PROCESSED / f"integrated_{n}.csv", nrows=0)
    feats = pc.feature_policy.feature_columns(pd.read_csv(pc.paths.PROCESSED / f"integrated_{n}.csv", nrows=50))
    num = df.select_dtypes("number")
    gaps = df["Date"].diff().dt.days
    rows.append({
        "dataset": n, "rows": len(df), "rows_README": exp[0], "cols": raw.shape[1], "cols_README": exp[1],
        "features_policy": len(feats), "features_README": exp[2],
        "start": df["Date"].min().date(), "start_README": exp[3], "end": df["Date"].max().date(), "end_README": exp[4],
        "NaN": int(df.isna().sum().sum()), "inf": int(np.isinf(num).sum().sum()),
        "dup_rows": int(df.duplicated().sum()), "dup_dates": int(df["Date"].duplicated().sum()),
        "date_monotonic": bool(df["Date"].is_monotonic_increasing),
        "max_gap_days": int(gaps.max()), "non_numeric_cols": ", ".join(c for c in raw.columns
                                                                       if c not in num.columns and c not in ("r_pct",)),
    })
basic = pd.DataFrame(rows)
basic["khop_README"] = ((basic.rows == basic.rows_README) & (basic.cols == basic.cols_README)
                        & (basic.features_policy == basic.features_README)
                        & (basic.start.astype(str) == basic.start_README) & (basic.end.astype(str) == basic.end_README))
pc.save_table(basic, "01_kiem_tra_co_ban")
basic.T

# %% [markdown]
# **Đọc kết quả:** nếu cột `khop_README` là True cho cả 4 file thì dữ liệu Kaggle khớp README về số dòng, số cột,
# số biến mô hình và khoảng ngày. Khoảng trống lớn nhất giữa hai dòng daily (≤ 5 ngày) tương ứng cuối tuần + ngày lễ.

# %%
per_year = pd.DataFrame({n: df.groupby("year").size() for n, df in data.items()}).fillna(0).astype(int)
pc.save_table(per_year.reset_index(), "01_so_dong_theo_nam")
per_year.T

# %% [markdown]
# Năm 2004 và 2026 không đầy đủ (bắt đầu 30/04/2004 sau giai đoạn warm-up; dữ liệu kết thúc tháng 10/2026).

# %% [markdown]
# ## 3. Kiểm chứng công thức biến mục tiêu
# README: `return_future = Close_rolladj[t+h] / Close_rolladj[t] − 1`, h = 7 phiên (daily) / 1 tuần (weekly);
# `target_binary = return_future > 2.5%` (1.5% với ngô weekly).

# %%
chk = []
for n, df in data.items():
    h = df.attrs["h"]
    rec = df["Close_rolladj"].shift(-h) / df["Close_rolladj"] - 1
    ok = rec.notna()
    thr = pc.THRESHOLD[n]
    chk.append({"dataset": n, "h": h, "so_dong_tinh_lai_duoc": int(ok.sum()),
                "max_sai_lech_return_future": float((df.loc[ok, "return_future"] - rec[ok]).abs().max()),
                "target_binary_khop_nguong": bool(((df["return_future"] > thr).astype(float) == df["target_binary"]).all()),
                "nguong": thr, "ty_le_duong": df["target_binary"].mean(),
                "target_reg_la_clip_30pct": bool(np.allclose(df["target_reg"], df["return_future"].clip(-.3, .3)))})
target_chk = pd.DataFrame(chk)
pc.save_table(target_chk, "01_kiem_chung_bien_muc_tieu", decimals=None)
target_chk

# %% [markdown]
# `h` dòng cuối mỗi file không tính lại được trong file (cần giá sau ngày cuối) — đã được pipeline tính từ dữ liệu
# thô rồi giữ lại. **Tỷ lệ dương không so sánh trực tiếp giữa ngô weekly (ngưỡng 1,5%) và các file khác (2,5%).**

# %% [markdown]
# ## 4. Chuỗi giá khử roll là nhân (multiplicative) — lợi suất % được bảo toàn

# %%
rr = []
for n in ["coffee_daily", "corn_daily"]:
    df = data[n]
    m = (df["is_roll_day"] == 0) & (df["is_roll_day"].shift(1) == 0)
    ra, rw = df["Close_rolladj"].pct_change(), df["Close"].pct_change()
    rr.append({"dataset": n, "max_chenh_loi_suat_ngay_khong_roll": float((ra - rw)[m].abs().max()),
               "so_ngay_roll": int(df["is_roll_day"].sum()),
               "Close_min": df["Close"].min(), "Close_rolladj_min": df["Close_rolladj"].min()})
pd.DataFrame(rr)

# %% [markdown]
# Ở ngày không roll, lợi suất của `Close_rolladj` trùng lợi suất giá giao dịch thô; chỉ bước nhảy ở ngày roll bị loại.
# Mức `Close_rolladj` trôi xa giá thật (min thấp hơn nhiều so với `Close`) nên **chỉ dùng lợi suất, không dùng mức giá này**.

# %% [markdown]
# ## 5. Vai trò và nhóm của từng biến

# %%
cat_rows = []
for n, df in data.items():
    raw_cols = pd.read_csv(pc.paths.PROCESSED / f"integrated_{n}.csv", nrows=0).columns
    for c in raw_cols:
        s = df[c]
        kind = ("Thời gian" if c == "Date" else "Nhị phân / định tính" if s.nunique() <= 3 or s.dtype == bool
                else "Định lượng")
        cat_rows.append({"dataset": n, "bien": c, "vai_tro": pc.variable_role(c), "nhom": pc.variable_group(c),
                         "loai": kind, "so_gia_tri_khac_nhau": int(s.nunique())})
catalog = pd.DataFrame(cat_rows)
pc.save_table(catalog, "01_danh_muc_bien")
summary = catalog.pivot_table(index=["vai_tro", "nhom"], columns="dataset", values="bien", aggfunc="count", fill_value=0)
pc.save_table(summary.reset_index(), "01_tom_tat_vai_tro_nhom")
summary

# %% [markdown]
# **Biến có nguy cơ rò rỉ / chỉ dùng đánh giá:** `return_future`, `target`, `target_*` (tính từ giá t+h) và
# `eval_exclude` (xét khoảng [t, t+h]). Trong các notebook sau, các biến này **chỉ** là biến kết quả (Y) hoặc điều kiện
# lọc mẫu trong phân tích độ nhạy — không bao giờ là biến giải thích. Mọi biến giải thích lấy từ `feature_policy.feature_columns`.

# %% [markdown]
# ## 6. Độ "cũ" của biến vĩ mô trên dữ liệu daily (tần suất thật của nguồn)

# %%
stale = []
for n in ["coffee_daily", "coffee_weekly"]:
    df = data[n]
    for c in ["usd_Close", "vix_close", "inf_CPI_YoY_pct", "enso_oni", "cot_nc_net_pct_oi", "xa_dxy_ret_5d",
              "temp_max_anom_7d", "Close_rolladj"]:
        stale.append({"dataset": n, "bien": c, "ty_le_dong_gia_tri_thay_doi": float((df[c].diff() != 0).iloc[1:].mean())})
stale = pd.DataFrame(stale).pivot(index="bien", columns="dataset", values="ty_le_dong_gia_tri_thay_doi")
pc.save_table(stale.reset_index(), "01_tan_suat_cap_nhat_bien")
stale

# %% [markdown]
# Trên daily, USD/BRL và VIX chỉ đổi giá trị ở ~1/5 số dòng (nguồn tuần được forward-fill), CPI/ENSO ~1/20 (tháng),
# COT ~1/5 (tuần). Vì vậy quan hệ của các biến này với lợi suất **không có thêm thông tin ở tần suất daily** — một lý do
# để dùng weekly làm mẫu kiểm định chính.

# %% [markdown]
# ## 7. Phụ thuộc thời gian của biến kết quả (quyết định phương pháp)

# %%
acf_rows = {}
for n, df in data.items():
    a = acf(df["r_pct"], nlags=10)
    b = acf(df["absr_pct"], nlags=10)
    acf_rows[n] = {**{f"ACF_r_lag{k}": a[k] for k in (1, 2, 5, 7)}, **{f"ACF_|r|_lag{k}": b[k] for k in (1, 2, 5, 7)}}
acf_tab = pd.DataFrame(acf_rows).T
pc.save_table(acf_tab.reset_index().rename(columns={"index": "dataset"}), "01_tu_tuong_quan_bien_ket_qua")
acf_tab.round(3)

# %%
fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharey=True)
for ax, n in zip(axes.ravel(), pc.DATASETS):
    df = data[n]
    lags = np.arange(1, 21)
    ax.bar(lags - 0.2, acf(df["r_pct"], nlags=20)[1:], width=0.4, label="Lợi suất r", color=COL[df.attrs["crop"]])
    ax.bar(lags + 0.2, acf(df["absr_pct"], nlags=20)[1:], width=0.4, label="|r|", color=COL["neutral"])
    ci = 1.96 / np.sqrt(len(df))
    ax.axhspan(-ci, ci, color="grey", alpha=0.15)
    ax.set_title(f"{pc.CROP_VI[df.attrs['crop']]} — {df.attrs['freq']} (n={len(df)})")
    ax.set_xlabel("Độ trễ (số dòng)")
    ax.set_ylabel("Tự tương quan")
axes[0, 0].legend()
fig.suptitle("Hình 1. Tự tương quan của lợi suất h kỳ tới (r) và độ lớn |r|", y=1.01)
fig.text(0, -0.03, "Daily: r là lợi suất 7 phiên nên các dòng liền kề chồng lấn 6/7 cửa sổ → tự tương quan cao giả tạo. "
         "Vùng xám: ±1,96/√n.\n" + pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H01_tu_tuong_quan")
plt.show()

# %% [markdown]
# **Quyết định phương pháp (dựa trên bảng/hình trên):**
# * Daily: tự tương quan bậc 1 của r ≈ 0,85 và giảm về ~0 ở bậc 7 — đúng cấu trúc cửa sổ 7 phiên chồng lấn. Các kiểm
#   định cổ điển (t-test, ANOVA, Pearson p-value) trên daily sẽ đánh giá quá cao cỡ mẫu hiệu dụng (~n/7).
# * Weekly: tự tương quan của r ≈ 0 → các tuần gần như không phụ thuộc tuyến tính về lợi suất; tuy nhiên |r| vẫn có
#   tự tương quan dương (biến động tụ cụm), nên kiểm định trên |r| cần sai số chuẩn HAC hoặc block bootstrap.
# * ⇒ **Weekly là mẫu kiểm định chính; daily dùng để kiểm tra độ nhạy với sai số chuẩn HAC (lag ≥ 2h).**

# %% [markdown]
# ## 8. Phân phối lợi suất và ngoại lai

# %%
dist = pd.DataFrame({n: pc.describe(df["r_pct"]) for n, df in data.items()}).T
from scipy.stats import jarque_bera
dist["JB_p"] = [jarque_bera(data[n]["r_pct"]).pvalue for n in dist.index]
dist["so_|z|>4"] = [int((np.abs((data[n]["r_pct"] - data[n]["r_pct"].mean()) / data[n]["r_pct"].std()) > 4).sum())
                    for n in dist.index]
pc.save_table(dist.reset_index().rename(columns={"index": "dataset"}), "01_phan_phoi_loi_suat")
dist.round(3)

# %% [markdown]
# Lợi suất có đuôi dày hơn phân phối chuẩn (kurtosis dư > 0, Jarque–Bera p rất nhỏ). Các giá trị cực trị là biến động
# thị trường có thật (ví dụ đợt tăng 2014 của cà phê đã được `label_check_report.txt` ghi nhận), **không loại bỏ**;
# thay vào đó các notebook sau dùng thống kê bền vững (median, Spearman, Kruskal–Wallis) song song với thống kê trung bình.

# %%
vals = []
for n in ["coffee_daily", "corn_daily"]:
    df = data[n]
    vals.append({"dataset": n,
                 "Close_ngoai_[Low,High]": int(((df["Close"] < df["Low"] - 1e-9) | (df["Close"] > df["High"] + 1e-9)).sum()),
                 "High<Low": int((df["High"] < df["Low"]).sum()), "Gia<=0": int((df["Close"] <= 0).sum()),
                 "Volume=0": int((df["Volume"] == 0).sum()),
                 "luong_mua_am": int((df["precipitation_sum"] < 0).sum()),
                 "Tmax_ngoai_[-30,50]": int(((df["temperature_2m_max"] < -30) | (df["temperature_2m_max"] > 50)).sum()),
                 "Tmin>Tmax": int((df["temperature_2m_min"] > df["temperature_2m_max"]).sum())})
validity = pd.DataFrame(vals)
pc.save_table(validity, "01_gia_tri_bat_thuong")
validity

# %% [markdown]
# ## 9. `eval_exclude`: tỷ lệ theo tháng (ảnh hưởng tới so sánh theo mùa vụ)

# %%
ee = pd.DataFrame({n: df.groupby("month")["eval_exclude"].mean() * 100 for n, df in data.items()})
pc.save_table(ee.reset_index(), "01_eval_exclude_theo_thang")
fig, ax = plt.subplots(figsize=(9, 3.4))
for n in pc.DATASETS:
    ax.plot(ee.index, ee[n], marker="o", lw=1.5, ls="-" if "daily" in n else "--",
            color=COL[n.split("_")[0]], label=n)
ax.set_xticks(range(1, 13))
ax.set_xlabel("Tháng của ngày quan sát t")
ax.set_ylabel("% dòng có eval_exclude = True")
ax.set_title("Hình 2. Tỷ lệ dòng bị loại khỏi đánh giá (cửa sổ nhãn chạm vùng sắp đáo hạn) theo tháng")
ax.legend(ncol=4, fontsize=8)
fig.text(0, -0.08, "Tháng 1 và 10 không có dòng nào bị loại; các tháng khác 27–74%. "
         "Lọc theo eval_exclude làm lệch cơ cấu tháng của mẫu.\n" + pc.SOURCE_NOTE, fontsize=8)
pc.save_fig(fig, "H02_eval_exclude_theo_thang")
plt.show()
ee.round(0)

# %% [markdown]
# **Hệ quả thiết kế:** `eval_exclude` được tạo để loại khỏi tập đánh giá mô hình các cửa sổ nhãn rơi vào hợp đồng sắp
# đáo hạn (thanh khoản thấp). Nhưng vì vùng loại trùng với lịch đáo hạn (tháng 3/5/7/9/12), lọc theo nó khiến tháng 1 và 10
# chiếm tỷ trọng lớn bất thường. Do đó: **phân tích chính dùng toàn bộ mẫu**; mẫu đã lọc `eval_exclude` dùng làm
# **phân tích độ nhạy** (đo mức thay đổi kết luận). Lưu ý `eval_exclude` nhìn vào tương lai, nên việc dùng nó để chọn mẫu
# chỉ hợp lệ cho phân tích hậu nghiệm, không phải cho dự báo.

# %% [markdown]
# ## 10. Tính dừng của biến kết quả và các biến giải thích được chọn (weekly)

# %%
st_rows = []
for n in ["coffee_weekly", "corn_weekly"]:
    df = data[n]
    cols = ["r_pct", "absr_pct"] + sum(pc.selected_x(df).values(), [])
    for c in cols:
        x = df[c].dropna()
        adf_p = adfuller(x, autolag="AIC")[1]
        with pd.option_context("mode.chained_assignment", None):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kpss_p = kpss(x, regression="c", nlags="auto")[1]
        st_rows.append({"dataset": n, "bien": c, "ADF_p": adf_p, "KPSS_p": kpss_p,
                        "ket_luan": ("Dừng" if adf_p < 0.05 and kpss_p > 0.05 else
                                     "Không dừng" if adf_p >= 0.05 and kpss_p <= 0.05 else "Không thống nhất / dai dẳng")})
stationarity = pd.DataFrame(st_rows)
pc.save_table(stationarity, "01_tinh_dung")
stationarity.pivot(index="bien", columns="dataset", values="ket_luan")

# %% [markdown]
# ADF (H0: có nghiệm đơn vị) và KPSS (H0: dừng) được dùng song song. KPSS báo p tối thiểu 0,01 / tối đa 0,10 (giá trị
# nội suy theo bảng). Biến "không thống nhất / dai dẳng" (ví dụ CPI YoY, z-score 1 năm, ENSO) có độ bền cao: hồi quy lợi suất
# lên các biến này dễ cho t-statistic thổi phồng → các notebook sau dùng sai số chuẩn HAC và kiểm tra theo giai đoạn.

# %% [markdown]
# ## 11. Daily và weekly có cùng nguồn — không phải hai mẫu độc lập

# %%
cons = []
for crop in ["coffee", "corn"]:
    d, w = data[f"{crop}_daily"], data[f"{crop}_weekly"]
    m = w[["Date", "Close_rolladj"]].merge(d[["Date", "Close_rolladj"]], on="Date", suffixes=("_w", "_d"))
    cons.append({"crop": crop, "tuan_co_phien_thu_hai_trung_ngay": len(m), "tong_tuan": len(w),
                 "max_lech_gia_%": float((m.Close_rolladj_w / m.Close_rolladj_d - 1).abs().max() * 100)})
pd.DataFrame(cons)

# %% [markdown]
# Weekly là tổng hợp `resample('W-MON')` của cùng chuỗi daily (giá đóng cửa cuối tuần). Hai tần suất **không** được gộp
# thành mẫu lớn hơn và không được xem là hai bằng chứng độc lập; weekly là phân tích chính, daily là kiểm tra độ nhạy.

# %% [markdown]
# ## 12. Bảng audit tổng hợp
# Bằng chứng từ dữ liệu lấy từ các bảng ở trên; bằng chứng từ GitHub trỏ tới file/dòng trong commit đã ghi ở mục 1.

# %%
def yes(b):
    return "Đạt" if b else "Không đạt"

audit = pd.DataFrame([
    ["Dữ liệu trong repository", "Không có CSV", "README.md: 'The data itself is not stored here'; .gitignore: dataset/data/",
     "Không tái lập được nếu thiếu Kaggle", "Major", "Ghi rõ nguồn Kaggle + SHA-256 (outputs/version_info.json)"],
    ["Khớp README (dòng, cột, số biến, ngày)", yes(basic.khop_README.all()), "tables/01_kiem_tra_co_ban.csv",
     "—", "—", "—"],
    ["NaN / inf / trùng lặp / thứ tự ngày", yes((basic.NaN == 0).all() and (basic.inf == 0).all()
                                                 and (basic.dup_rows == 0).all() and basic.date_monotonic.all()),
     "tables/01_kiem_tra_co_ban.csv", "—", "—", "—"],
    ["Công thức return_future & target_binary", yes(target_chk.target_binary_khop_nguong.all()
                                                    and (target_chk.max_sai_lech_return_future < 1e-12).all()),
     "tables/01_kiem_chung_bien_muc_tieu.csv", "Ngưỡng khác nhau (ngô weekly 1,5%)", "Minor",
     "Không so sánh tỷ lệ nhãn giữa file khác ngưỡng; dùng r liên tục"],
    ["Lợi suất daily chồng lấn", "Có (ACF bậc 1 ≈ 0,85)", "tables/01_tu_tuong_quan_bien_ket_qua.csv; H01",
     "p-value cổ điển bị thổi phồng", "Critical (nếu bỏ qua)", "Weekly làm mẫu chính; daily dùng HAC lag ≥ 2h"],
    ["Biến động tụ cụm (|r|)", "Có", "tables/01_tu_tuong_quan_bien_ket_qua.csv",
     "Vi phạm giả định độc lập của ANOVA trên |r|", "Major", "HAC + block bootstrap"],
    ["eval_exclude theo tháng", "Lệch mạnh (T1, T10 = 0%)", "tables/01_eval_exclude_theo_thang.csv; H02",
     "Lọc theo eval_exclude làm lệch so sánh mùa vụ", "Major", "Mẫu đầy đủ là chính; mẫu đã lọc là độ nhạy"],
    ["Biến vĩ mô trên daily", "Cập nhật tuần/tháng (forward-fill)", "tables/01_tan_suat_cap_nhat_bien.csv",
     "Daily không thêm thông tin; tương quan giả do lặp giá trị", "Minor", "Phân tích vĩ mô trên weekly"],
    ["Đuôi dày / ngoại lai lợi suất", "Có", "tables/01_phan_phoi_loi_suat.csv",
     "Trung bình và Pearson nhạy với cực trị", "Minor", "Báo cáo song song median/Spearman/Kruskal; không xóa ngoại lai"],
    ["Close ngoài [Low, High]", "; ".join(f"{r.dataset}: {r['Close_ngoai_[Low,High]']} phiên" for _, r in validity.iterrows()),
     "tables/01_gia_tri_bat_thuong.csv; dataset/docs/label_check_20261112/label_check_report.txt [2]",
     "Lỗi dữ liệu Yahoo ở High/Low; ảnh hưởng hl_range_*", "Minor", "Không dùng hl_range_* trong phân tích chính"],
    ["Khử roll cà phê", "18/119 lần roll lệch ngày", "label_check_report.txt [1a]",
     "Bước nhảy roll còn sót trong r quanh ngày roll", "Minor", "Độ nhạy: loại các tuần có is_roll_day"],
    ["Tính point-in-time", "Một phần", "09b_extra_preprocessing.py dòng 75–117 (COT, ENSO, liên thị trường theo ngày khả dụng); "
     "DS108_LEAKFIX_COMPARISON_20261111.md dòng 143–149",
     "Thời tiết là reanalysis (ERA5, có hiệu chỉnh hồi tố); chưa có timestamp trong phiên", "Minor",
     "Ghi trong phần hạn chế; diễn giải là liên hệ thống kê, không phải khả năng dự báo thời gian thực"],
    ["Thời tiết là trung bình 5 vùng", "Có", "11_data_integration.py dòng 395–396 (groupby(level=0).mean())",
     "Làm loãng cú sốc cục bộ", "Minor", "Ghi trong hạn chế"],
    ["Notebook phan-tich-du-lieu/ có sẵn", "Chỉ 1 ô đọc dữ liệu / notebook", "01_hieu_du_lieu.ipynb … 04_phan_tich.ipynb",
     "Chưa có phân tích", "Major", "Xây mới trong phan-tich-du-lieu/thong_ke/ (không sửa notebook gốc)"],
], columns=["Hạng mục", "Trạng thái", "Bằng chứng", "Vấn đề / rủi ro", "Mức độ", "Đề xuất / hành động"])
pc.save_table(audit, "01_bang_audit", decimals=None)
audit

# %% [markdown]
# ## 13. Tập giá trị của 19 biến giải thích (weekly, từng mặt hàng) — dùng cho Bảng A1 của báo cáo

# %%
tg_rows = []
for grp, cols in pc.SELECTED_X.items():
    for x in cols:
        row = {"bien": x, "mo_ta": pc.X_LABEL.get(x, x), "nhom_bien": grp}
        for crop in ("coffee", "corn"):
            s = data[f"{crop}_weekly"][x] if x in data[f"{crop}_weekly"] else pd.Series(dtype=float)
            row[f"min_{crop}"], row[f"max_{crop}"] = s.min(), s.max()
            row[f"n_{crop}"] = int(s.notna().sum())
        tg_rows.append(row)
tap_gia_tri = pd.DataFrame(tg_rows)
assert len(tap_gia_tri) == 19 and tap_gia_tri[["n_coffee", "n_corn"]].min().min() == len(data["coffee_weekly"])
pc.save_table(tap_gia_tri, "01_tap_gia_tri")
tap_gia_tri
