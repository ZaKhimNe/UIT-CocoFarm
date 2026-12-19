# %% [markdown]
# # 02 — Chốt mục tiêu, gom nhóm và so sánh nhóm
#
# **Đầu vào:** kết quả audit (notebook 01). **Đầu ra:** bảng mục tiêu – câu hỏi – phương pháp; định nghĩa nhóm;
# thống kê mô tả theo nhóm với khoảng tin cậy block bootstrap; hình H03–H09; các dòng Findings Log của phần này.
#
# Quy ước dùng xuyên suốt:
# * **r** = `return_future` × 100: lợi suất (%) của giá USD đã khử roll trong h kỳ **sau** t (weekly: 1 tuần).
# * **|r|** = độ lớn biến động của kỳ kế tiếp (%), thước đo biến động đơn giản, không phụ thuộc hướng.
# * Mọi biến dùng để chia nhóm chỉ dùng thông tin **tại hoặc trước t**. r và |r| là kết quả hậu nghiệm.
# * Mẫu chính: **weekly, toàn bộ dòng**. Độ nhạy: daily (HAC) và weekly đã lọc `eval_exclude`.

# %%
import sys
from pathlib import Path
here = Path.cwd().resolve()
sys.path.insert(0, str(next(p for p in [here, *here.parents, here / "phan-tich-du-lieu" / "thong_ke"]
                            if (p / "pda_common.py").exists())))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import pda_common as pc

COL = pc.set_style()
pd.set_option("display.width", 200, "display.max_columns", 30)
data = pc.load_all()
W = {c: data[f"{c}_weekly"] for c in ("coffee", "corn")}
findings = []

# %% [markdown]
# ## 1. Mục tiêu và câu hỏi nghiên cứu
#
# **Mục tiêu tổng quát.** Mô tả và kiểm định thống kê đặc điểm biến động giá hợp đồng tương lai cà phê Arabica (KC=F)
# và ngô (ZC=F) giai đoạn 2004–2026: so sánh lợi suất và độ lớn biến động giữa hai mặt hàng, giữa các giai đoạn mùa vụ,
# chế độ biến động thị trường và điều kiện khí hậu; lượng hóa mối liên hệ thống kê (không suy ra nhân quả) giữa các nhóm
# yếu tố thị trường, thời tiết, vĩ mô, vị thế giao dịch và khí hậu với lợi suất và biến động của tuần kế tiếp, có kiểm soát
# phụ thuộc thời gian và kiểm định nhiều giả thuyết.
#
# Đồ án **không** huấn luyện mô hình học máy; hồi quy chỉ dùng như công cụ kiểm định và kiểm soát biến.

# %%
objectives = pd.DataFrame([
    ["MT1", "Mô tả và so sánh phân phối lợi suất tuần, độ lớn biến động của cà phê và ngô (2004–2026)",
     "CH1 (mô tả): Lợi suất tuần của hai mặt hàng khác nhau thế nào về trung bình, độ phân tán, độ lệch, đuôi, mức tụ cụm và theo thời kỳ?",
     "Trung bình ≈ 0; đuôi dày; biến động tụ cụm; cà phê biến động hơn ngô",
     "r, |r|, volatility_20d (weekly; daily để đối chiếu)",
     "Thống kê mô tả; CI trung bình HAC; tỷ số độ lệch chuẩn với CI block bootstrap; ACF",
     "Bảng 02_mo_ta_*; H03–H05"],
    ["MT2", "So sánh lợi suất và biến động giữa các giai đoạn mùa vụ",
     "CH2a (so sánh nhóm, kiểm định): r và |r| tuần kế tiếp có khác nhau giữa các giai đoạn mùa vụ không?",
     "H2a: trung bình r không khác (lịch mùa vụ đã biết trước); H2b: |r| khác, cao hơn ở giai đoạn rủi ro thời tiết (ngô: thụ phấn T7)",
     "season (cal_is_*), r, |r|",
     "Mô tả theo nhóm + CI block bootstrap; Welch ANOVA, Kruskal–Wallis, hồi quy biến giả HAC (NB05)",
     "Bảng 02_nhom_season; H06; ANOVA A1"],
    ["MT3", "Đánh giá tính tụ cụm của biến động qua chế độ biến động hiện tại",
     "CH2b (so sánh nhóm, liên hệ): |r| và tỷ lệ tăng mạnh của tuần kế tiếp có khác nhau theo chế độ biến động tại t không? Có tương tác với mùa vụ không?",
     "H3: |r| tăng dần theo chế độ Thấp → Cao; tỷ lệ tăng mạnh (r > ngưỡng) cao hơn khi biến động cao",
     "vol_regime (tercile mở rộng của volatility_20d), |r|, target_binary",
     "So sánh nhóm; Chi-square + Cramér's V; two-way ANOVA (season × vol_regime) với HAC (NB05)",
     "Bảng 02_nhom_vol_regime; H07; ANOVA A3"],
    ["MT4", "So sánh theo điều kiện khí hậu (ENSO) và độ ẩm vùng trồng",
     "CH2c (so sánh nhóm, kiểm định): r và |r| có khác nhau giữa pha ENSO (La Niña/Trung tính/El Niño) và giữa điều kiện khô/bình thường/ẩm không?",
     "Kỳ vọng yếu; nếu có, thể hiện ở |r| hơn là r",
     "enso_phase (ONI ±0,5), moisture (tercile mở rộng water_balance_anom_90d), r, |r|",
     "So sánh nhóm; Welch ANOVA/Kruskal–Wallis + HAC + bootstrap (NB05)",
     "Bảng 02_nhom_enso, 02_nhom_moisture; H08–H09; ANOVA A2"],
    ["MT5", "Lượng hóa liên hệ hai biến và nhiều biến giữa các yếu tố tại t với r, |r| tuần kế tiếp",
     "CH3 (liên hệ): Biến nào có liên hệ thống kê với r và |r| sau hiệu chỉnh FDR và HAC? Liên hệ có ổn định theo thời kỳ và còn tồn tại khi kiểm soát các nhóm biến khác không?",
     "H5a: liên hệ với r yếu (|ρ| < 0,1) và không ổn định; H5b: |r| liên hệ rõ với biến động quá khứ và VIX",
     "19 biến chọn lọc thuộc 6 nhóm (pc.SELECTED_X)",
     "Spearman + hồi quy HAC, BH-FDR, ổn định theo 2 nửa mẫu, CCF; hồi quy đa biến HAC, VIF, Wald theo nhóm, R² ngoài mẫu, PCA khối thời tiết",
     "Bảng 03_*, 04_*; H10–H15"],
    ["MT6", "Dự báo độ lớn biến động |r| tuần kế tiếp và so sánh với mô hình chuẩn",
     "CH4 (dự báo): Có dự báo |r| tuần kế tiếp tốt hơn đường trung bình và naive không? Mô hình dựa vào biến nào?",
     "Kỳ vọng: cải thiện nhỏ nếu có, vì |r| có cấu trúc nhưng nhiễu lớn",
     "19 biến chọn lọc + biến giả mùa vụ; trọng số tuần rủi ro w",
     "Hồi quy tuyến tính, LSTM, bản có trọng số và shrinkage; MAE, RMSE, R² ngoài mẫu, R²_w; permutation importance (NB07, NB09)",
     "Bảng 07_*, 09_*; H19–H20"],
], columns=["ID", "Mục tiêu", "Câu hỏi nghiên cứu", "Giả thuyết / kỳ vọng", "Biến", "Phương pháp", "Đầu ra"])
pc.save_table(objectives, "02_muc_tieu_cau_hoi", decimals=None)
objectives

# %% [markdown]
# **Phạm vi.**
# * Cả cà phê và ngô, phân tích **riêng từng mặt hàng** (lịch mùa vụ, vùng thời tiết và ngưỡng nhãn khác nhau).
# * **Weekly là mẫu kiểm định chính** (n = 1.167 tuần mỗi mặt hàng): lợi suất 1 tuần không chồng lấn (ACF bậc 1 ≈ 0, NB01).
#   Daily chỉ dùng để mô tả và kiểm tra độ nhạy với sai số chuẩn HAC, vì lợi suất 7 phiên chồng lấn (ACF bậc 1 ≈ 0,85).
# * Phân tích mô tả + kiểm định giả thuyết trên dữ liệu quan sát. **Có thể** kết luận về khác biệt/liên hệ thống kê trong mẫu;
#   **không thể** kết luận nhân quả, cũng không suy ra lợi nhuận giao dịch.
# * Không so sánh tỷ lệ `target_binary` giữa ngô weekly (ngưỡng 1,5%) với các file khác; khi so sánh hai mặt hàng dùng
#   cùng một ngưỡng tính lại từ r.

# %% [markdown]
# ## 2. MT1 — Mô tả lợi suất và biến động của hai mặt hàng

# %%
rows = []
for crop, df in W.items():
    lags = pc.nw_lags(len(df))
    for var, lab in [("r_pct", "r (%)"), ("absr_pct", "|r| (%)")]:
        d = pc.describe(df[var])
        m, lo, hi = pc.mean_ci_hac(df[var], lags)
        rows.append({"mat_hang": pc.CROP_VI[crop], "bien": lab, **d, "mean_CI95_lo_HAC": lo, "mean_CI95_hi_HAC": hi})
    rows.append({"mat_hang": pc.CROP_VI[crop], "bien": "P(r > 2,5%)", "n": len(df), "mean": (df.r_pct > 2.5).mean()})
    rows.append({"mat_hang": pc.CROP_VI[crop], "bien": "P(r < −2,5%)", "n": len(df), "mean": (df.r_pct < -2.5).mean()})
desc = pd.DataFrame(rows)
pc.save_table(desc, "02_mo_ta_loi_suat_tuan")
desc.round(3)

# %%
# Tỷ số độ lệch chuẩn cà phê / ngô (cùng các tuần) với CI block bootstrap
both = W["coffee"][["Date", "r_pct"]].merge(W["corn"][["Date", "r_pct"]], on="Date", suffixes=("_cf", "_cn"))
rng = np.random.default_rng(pc.SEED)
blk = pc.block_len(len(both))
ratios = []
for _ in range(4000):
    i = pc.block_bootstrap_idx(len(both), blk, rng)
    ratios.append(both.r_pct_cf.values[i].std(ddof=1) / both.r_pct_cn.values[i].std(ddof=1))
sd_ratio = {"n_tuan_chung": len(both), "sd_cafe": both.r_pct_cf.std(), "sd_ngo": both.r_pct_cn.std(),
            "ty_so": both.r_pct_cf.std() / both.r_pct_cn.std(),
            "CI95_lo": np.percentile(ratios, 2.5), "CI95_hi": np.percentile(ratios, 97.5), "block": blk,
            "tuong_quan_r_hai_mat_hang_spearman": both[["r_pct_cf", "r_pct_cn"]].corr("spearman").iloc[0, 1]}
pc.save_json(sd_ratio, "02_ty_so_do_lech_chuan")
sd_ratio

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True)
for crop, df in W.items():
    idx = df["Close_rolladj"] / df["Close_rolladj"].iloc[0] * 100
    axes[0].plot(df.Date, idx, color=COL[crop], lw=1.2, label=pc.CROP_VI[crop])
    axes[1].plot(df.Date, df["volatility_20d"] * 100, color=COL[crop], lw=1, label=pc.CROP_VI[crop])
axes[0].set_yscale("log")
axes[0].set_ylabel("Chỉ số giá khử roll\n(tuần đầu = 100, thang log)")
axes[0].set_title("Hình 3. Diễn biến giá (khử roll) và biến động 20 phiên của cà phê và ngô, 2004–2026")
axes[0].legend()
axes[1].set_ylabel("Biến động 20 phiên\n(năm hóa, %)")
axes[1].set_xlabel("Tuần (nhãn thứ Hai)")
fig.text(0, -0.04, f"n = {len(W['coffee'])} tuần mỗi mặt hàng. Chỉ số giá dựa trên Close_rolladj (khử bước nhảy roll, "
         "nên mức giá không trùng giá niêm yết).\n" + pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H03_gia_va_bien_dong")
plt.show()

# %%
from scipy import stats
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
bins = np.linspace(-18, 26, 70)
for crop, df in W.items():
    axes[0].hist(df.r_pct, bins=bins, density=True, alpha=0.55, color=COL[crop],
                 label=f"{pc.CROP_VI[crop]} (n={len(df)}, sd={df.r_pct.std():.2f})")
    xs = np.linspace(-18, 26, 300)
    axes[0].plot(xs, stats.norm.pdf(xs, df.r_pct.mean(), df.r_pct.std()), color=COL[crop], lw=1, ls="--")
    s = np.sort(df.r_pct.values)
    axes[1].plot(np.sort(stats.norm.ppf((np.arange(1, len(s) + 1) - 0.5) / len(s))),
                 (s - s.mean()) / s.std(), ".", ms=2.5, color=COL[crop], label=pc.CROP_VI[crop])
    axes[2].plot(np.sort(df.r_pct), np.arange(1, len(df) + 1) / len(df), color=COL[crop], label=pc.CROP_VI[crop])
axes[0].set_title("Phân phối r (nét đứt: chuẩn cùng mean/sd)")
axes[0].set_xlabel("Lợi suất tuần kế tiếp r (%)"); axes[0].set_ylabel("Mật độ"); axes[0].legend(fontsize=7.5)
axes[1].plot([-4, 4], [-4, 4], color="grey", lw=0.8)
axes[1].set_title("Q–Q so với phân phối chuẩn"); axes[1].set_xlabel("Phân vị chuẩn"); axes[1].set_ylabel("r chuẩn hóa")
axes[2].set_title("ECDF của r"); axes[2].set_xlabel("r (%)"); axes[2].set_ylabel("Tỷ lệ tích lũy"); axes[2].legend()
fig.suptitle("Hình 4. Phân phối lợi suất tuần kế tiếp: cà phê rộng hơn ngô, cả hai có đuôi dày hơn phân phối chuẩn", y=1.03)
fig.text(0, -0.06, pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H04_phan_phoi_loi_suat")
plt.show()

# %%
# Biến động theo năm (độ lệch chuẩn r tuần, năm hóa) — đo thay đổi chế độ theo thời gian
yv = pd.DataFrame({pc.CROP_VI[c]: df.groupby("year")["r_pct"].std() * np.sqrt(52) for c, df in W.items()})
yn = W["coffee"].groupby("year").size()
yv["so_tuan"] = yn
pc.save_table(yv.reset_index(), "02_bien_dong_theo_nam")
fig, ax = plt.subplots(figsize=(10, 3.4))
for c in ("coffee", "corn"):
    ax.plot(yv.index, yv[pc.CROP_VI[c]], marker="o", color=COL[c], label=pc.CROP_VI[c])
ax.set_xlabel("Năm"); ax.set_ylabel("Độ lệch chuẩn r tuần × √52 (%)")
ax.set_title("Hình 5. Biến động lợi suất tuần theo năm")
ax.legend()
fig.text(0, -0.1, "2004 và 2026 không đủ năm (lần lượt " + f"{yn.iloc[0]} và {yn.iloc[-1]} tuần).\n" + pc.SOURCE_NOTE, fontsize=8)
pc.save_fig(fig, "H05_bien_dong_theo_nam")
plt.show()
yv.round(1).T

# %%
d_cf = desc[(desc.mat_hang == "Cà phê") & (desc.bien == "r (%)")].iloc[0]
d_cn = desc[(desc.mat_hang == "Ngô") & (desc.bien == "r (%)")].iloc[0]
findings += [
    dict(ID="F01", cau_hoi="CH1", bien_nhom="r tuần, cà phê vs ngô",
         phat_hien=f"Trung bình r tuần không khác 0 ở cả hai mặt hàng: cà phê {d_cf['mean']:.3f}% "
                   f"(CI95 HAC [{d_cf.mean_CI95_lo_HAC:.3f}; {d_cf.mean_CI95_hi_HAC:.3f}]), ngô {d_cn['mean']:.3f}% "
                   f"([{d_cn.mean_CI95_lo_HAC:.3f}; {d_cn.mean_CI95_hi_HAC:.3f}])",
         bang_chung="tables/02_mo_ta_loi_suat_tuan.csv", ho_tro_thong_ke="CI95 trung bình với sai số chuẩn HAC",
         loai="Đã kiểm định (CI)", do_tin_cay="Cao", han_che="Trung bình bị chi phối bởi giai đoạn xu hướng; không nói gì về khả năng dự báo",
         buoc_tiep="—", du_lieu="weekly 2004-06-21→2026-10-26", n=f"{int(d_cf.n)} / {int(d_cn.n)}"),
    dict(ID="F02", cau_hoi="CH1", bien_nhom="Độ lệch chuẩn r tuần",
         phat_hien=f"Cà phê biến động hơn ngô: sd r tuần {sd_ratio['sd_cafe']:.2f}% so với {sd_ratio['sd_ngo']:.2f}%, "
                   f"tỷ số {sd_ratio['ty_so']:.2f} (CI95 block bootstrap [{sd_ratio['CI95_lo']:.2f}; {sd_ratio['CI95_hi']:.2f}])",
         bang_chung="outputs/02_ty_so_do_lech_chuan.json; H04", ho_tro_thong_ke=f"Moving-block bootstrap, khối {blk} tuần, B=4000",
         loai="Đã kiểm định (CI)", do_tin_cay="Cao", han_che="Tỷ số thay đổi theo năm (H05)", buoc_tiep="—",
         du_lieu="weekly, các tuần chung", n=str(len(both))),
    dict(ID="F03", cau_hoi="CH1", bien_nhom="Hình dạng phân phối r tuần",
         phat_hien=f"Đuôi dày hơn chuẩn: kurtosis dư cà phê {d_cf['kurt']:.2f}, ngô {d_cn['kurt']:.2f}; độ lệch cà phê {d_cf['skew']:.2f} (lệch phải), ngô {d_cn['skew']:.2f}",
         bang_chung="tables/02_mo_ta_loi_suat_tuan.csv; tables/01_phan_phoi_loi_suat.csv (JB p≈0)",
         ho_tro_thong_ke="Jarque–Bera (NB01)", loai="Mô tả + kiểm định phân phối", do_tin_cay="Cao",
         han_che="Ước lượng moment bậc cao nhạy với vài tuần cực trị", buoc_tiep="Dùng thống kê bền vững song song",
         du_lieu="weekly", n=f"{int(d_cf.n)} / {int(d_cn.n)}"),
    dict(ID="F04", cau_hoi="CH1", bien_nhom="Biến động theo năm",
         phat_hien=f"Biến động năm hóa thay đổi mạnh theo năm: cà phê thấp nhất {yv['Cà phê'].min():.1f}% (năm {yv['Cà phê'].idxmin()}), "
                   f"cao nhất {yv['Cà phê'].max():.1f}% (năm {yv['Cà phê'].idxmax()}); ngô thấp nhất {yv['Ngô'].min():.1f}% "
                   f"(năm {yv['Ngô'].idxmin()}), cao nhất {yv['Ngô'].max():.1f}% (năm {yv['Ngô'].idxmax()})",
         bang_chung="tables/02_bien_dong_theo_nam.csv; H05", ho_tro_thong_ke="Mô tả", loai="Mô tả", do_tin_cay="Trung bình",
         han_che="Mỗi năm chỉ ~52 tuần; năm 2004, 2026 không đủ", buoc_tiep="Kiểm tra ổn định kết quả theo 3 thời kỳ",
         du_lieu="weekly", n="theo năm"),
]

# %% [markdown]
# ## 3. Thiết kế nhóm
#
# | Cách gom | Biến | Quy tắc (chỉ dùng thông tin ≤ t) | Lý do |
# |---|---|---|---|
# | Mùa vụ | `cal_is_*` | Cà phê: Thu hoạch T5–T8, Ra hoa T9–T11, Ngoài vụ. Ngô: Gieo trồng T4–T5, Thụ phấn T7, Thu hoạch T9–T11, Ngoài vụ | Lịch nông vụ cố định trong `dataset/config/coordinates.json`, biết trước |
# | Chế độ biến động | `volatility_20d` | Tercile theo **hạng phần trăm mở rộng** (so với mọi tuần trước đó, tối thiểu 52 tuần) | Tránh dùng ngưỡng tính trên toàn mẫu (nhìn tương lai) |
# | Pha ENSO | `enso_oni` | ONI ≥ +0,5 El Niño; ≤ −0,5 La Niña; còn lại Trung tính | Ngưỡng chuẩn NOAA, không tự chọn; ONI đã gắn ngày khả dụng |
# | Độ ẩm vùng trồng | `water_balance_anom_90d` | Tercile mở rộng: Khô / Bình thường / Ẩm | Dị thường so với khí hậu nền của giai đoạn train |
# | Thời kỳ | `year` | 2004–2010, 2011–2017, 2018–2026 | Kiểm tra ổn định theo thời gian |
#
# Phân tích độ nhạy của ngưỡng: (i) tercile cố định tính trên 70% đầu mẫu; (ii) ENSO với ngưỡng ±1,0 (pha trung bình–mạnh).
# **Không dùng phân cụm (clustering):** các câu hỏi nghiên cứu đã có biến nhóm mang ý nghĩa nông học/thị trường rõ ràng;
# cụm thuật toán khó diễn giải và khó bảo vệ hơn mà không trả lời thêm câu hỏi nào.

# %%
for crop, df in W.items():
    df["season"] = pc.season_group(df)
    df["vol_regime"] = pc.vol_regime(df)
    df["enso_phase"] = pc.enso_phase(df)
    df["moisture"] = pc.moisture_group(df)
    df["period"] = pc.period_group(df)
    ref = df["Date"] <= pc.train_cut(df)
    df["vol_regime_fixed"] = pc.fixed_tercile(df["volatility_20d"], ref)
    df["enso_phase_1"] = pc.enso_phase(df, thr=1.0)

size_rows = []
for crop, df in W.items():
    for g in ["season", "vol_regime", "vol_regime_fixed", "enso_phase", "enso_phase_1", "moisture", "period"]:
        vc = df[g].value_counts(dropna=False).sort_index()
        for k, v in vc.items():
            size_rows.append({"mat_hang": pc.CROP_VI[crop], "cach_gom": g, "nhom": str(k), "n": int(v),
                              "ty_le": v / len(df)})
sizes = pd.DataFrame(size_rows)
pc.save_table(sizes, "02_kich_thuoc_nhom")
sizes.pivot_table(index=["cach_gom", "nhom"], columns="mat_hang", values="n")

# %% [markdown]
# `nan` trong các nhóm tercile mở rộng là 51 tuần đầu tiên (chưa đủ lịch sử để xếp hạng) — bị loại khỏi so sánh đó.
# Nhóm nhỏ nhất (ví dụ "Thụ phấn (T7)" của ngô, El Niño mạnh) vẫn có ≥ 60 tuần; với ENSO ngưỡng ±1,0 một số nhóm
# chỉ còn vài chục tuần nên chỉ dùng làm độ nhạy.

# %% [markdown]
# ## 4. So sánh nhóm: thống kê mô tả và khoảng tin cậy block bootstrap
# Với mỗi cách gom và mỗi mặt hàng: n, trung bình, trung vị, độ lệch chuẩn, IQR của r và |r|; trung bình có CI95 block
# bootstrap (khối 10 tuần, B = 2000) và chênh lệch so với nhóm tham chiếu (nhóm đầu tiên) kèm CI95.

# %%
def group_table(df, g, crop):
    out = []
    blk = pc.block_len(len(df))
    for var in ["r_pct", "absr_pct"]:
        bt = pc.boot_group_means(df[var], df[g], block=blk, B=2000)
        for _, b in bt.iterrows():
            s = df.loc[df[g].astype(str) == b.nhom, var]
            d = pc.describe(s)
            out.append({"mat_hang": pc.CROP_VI[crop], "cach_gom": g, "bien": var, "nhom": b.nhom, "n": d["n"],
                        "mean": d["mean"], "median": d["median"], "sd": d["sd"], "var": d["var"], "min": d["min"],
                        "q1": d["q1"], "q3": d["q3"], "max": d["max"], "iqr": d["iqr"],
                        "mean_CI95_lo": b.mean_lo, "mean_CI95_hi": b.mean_hi, "nhom_tham_chieu": b.ref,
                        "chenh_vs_tham_chieu": b.diff_vs_ref, "chenh_CI95_lo": b.diff_lo, "chenh_CI95_hi": b.diff_hi,
                        "ty_le_target_binary": df.loc[df[g].astype(str) == b.nhom, "target_binary"].mean()})
    return pd.DataFrame(out)

group_tabs = {}
for g in ["season", "vol_regime", "enso_phase", "moisture", "period"]:
    t = pd.concat([group_table(W[c], g, c) for c in ("coffee", "corn")])
    group_tabs[g] = t
    pc.save_table(t, f"02_nhom_{g}")

# độ nhạy ngưỡng
sens = pd.concat([group_table(W[c], g, c) for c in ("coffee", "corn") for g in ["vol_regime_fixed", "enso_phase_1"]])
pc.save_table(sens, "02_nhom_do_nhay_nguong")
show = ["mat_hang", "bien", "nhom", "n", "mean", "median", "sd", "mean_CI95_lo", "mean_CI95_hi",
        "chenh_vs_tham_chieu", "chenh_CI95_lo", "chenh_CI95_hi"]
group_tabs["season"][show].round(3)

# %%
def plot_groups(g, title, fname, note):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
    for j, crop in enumerate(("coffee", "corn")):
        df = W[crop]
        cats = [c for c in df[g].cat.categories if (df[g] == c).any()]
        t = group_tabs[g]
        for i, (var, lab) in enumerate([("absr_pct", "|r| tuần kế tiếp (%)"), ("r_pct", "r tuần kế tiếp (%)")]):
            ax = axes[i, j]
            vals = [df.loc[df[g] == c, var].values for c in cats]
            parts = ax.violinplot(vals, showextrema=False, widths=0.8)
            for p in parts["bodies"]:
                p.set_facecolor(COL[crop]); p.set_alpha(0.25)
            ax.boxplot(vals, widths=0.18, showfliers=False, medianprops={"color": "black"})
            tt = t[(t.mat_hang == pc.CROP_VI[crop]) & (t.bien == var)].set_index("nhom").loc[cats]
            ax.errorbar(np.arange(1, len(cats) + 1) + 0.28, tt["mean"],
                        yerr=[tt["mean"] - tt.mean_CI95_lo, tt.mean_CI95_hi - tt["mean"]],
                        fmt="D", color=COL["accent"], ms=4, capsize=3, label="Trung bình ± CI95 (block bootstrap)")
            ax.set_xticks(range(1, len(cats) + 1))
            ax.set_xticklabels([f"{c.replace(' (', chr(10) + '(')}\nn={int(tt.loc[c, 'n'])}" for c in cats], fontsize=7.5)
            ax.set_ylabel(lab)
            lim = np.nanpercentile(np.concatenate(vals), [0.5, 99.5])
            ax.set_ylim(lim[0] - 0.5, lim[1] + 0.5)
            if var == "r_pct":
                ax.axhline(0, color="grey", lw=0.8)
            ax.set_title(f"{pc.CROP_VI[crop]}")
    axes[0, 0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle(title, y=1.01)
    fig.text(0, -0.04, note + " Trục tung cắt ở phân vị 0,5–99,5% để dễ đọc; thống kê tính trên toàn bộ dữ liệu.\n"
             + pc.SOURCE_NOTE, fontsize=8)
    fig.tight_layout()
    pc.save_fig(fig, fname)
    plt.show()

plot_groups("season", "Hình 6. Độ lớn biến động |r| và lợi suất r tuần kế tiếp theo giai đoạn mùa vụ",
            "H06_mua_vu", "Weekly 2004–2026, mẫu đầy đủ.")

# %%
plot_groups("vol_regime", "Hình 7. |r| và r tuần kế tiếp theo chế độ biến động tại t (tercile mở rộng của volatility_20d)",
            "H07_che_do_bien_dong", "51 tuần đầu không xếp nhóm (chưa đủ lịch sử).")

# %%
plot_groups("enso_phase", "Hình 8. |r| và r tuần kế tiếp theo pha ENSO (ONI ±0,5, theo ngày khả dụng)",
            "H08_enso", "ONI khả dụng khoảng 6 tuần sau khi mùa 3 tháng kết thúc.")

# %%
plot_groups("moisture", "Hình 9. |r| và r tuần kế tiếp theo điều kiện độ ẩm vùng trồng (tercile mở rộng water_balance_anom_90d)",
            "H09_do_am", "Độ ẩm là trung bình 5 vùng trồng chính mỗi mặt hàng.")

# %% [markdown]
# ### Tỷ lệ tăng mạnh theo chế độ biến động (biến định tính × định tính)
# `target_binary` (r > ngưỡng của từng file). Kiểm định chi-bình phương và Cramér's V; vì tuần liền kề có biến động tụ cụm,
# p-value được kiểm tra lại bằng hồi quy logistic với sai số chuẩn HAC.

# %%
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency
ct_rows = []
for crop, df in W.items():
    d = df.dropna(subset=["vol_regime"])
    tab = pd.crosstab(d["vol_regime"], d["target_binary"])
    chi2, p, dof, _ = chi2_contingency(tab, correction=False)
    lg = smf.logit("target_binary ~ C(vol_regime)", data=d.assign(vol_regime=d.vol_regime.astype(str))).fit(
        disp=0, cov_type="HAC", cov_kwds={"maxlags": pc.nw_lags(len(d))})
    wald = lg.wald_test(" , ".join(n for n in lg.params.index if n.startswith("C(")), scalar=True)
    ct_rows.append({"mat_hang": pc.CROP_VI[crop], "nguong_target": pc.THRESHOLD[f"{crop}_weekly"],
                    **{f"ty_le_{k}": v for k, v in d.groupby("vol_regime", observed=True)["target_binary"].mean().items()},
                    "n": len(d), "chi2": chi2, "df": dof, "p_chi2": p, "cramers_v": pc.cramers_v(tab),
                    "wald_HAC_stat": float(wald.statistic), "p_logit_HAC": float(wald.pvalue)})
ct = pd.DataFrame(ct_rows)
pc.save_table(ct, "02_target_theo_che_do_bien_dong")
ct.round(4)

# %% [markdown]
# ## 5. Ghi nhận phát hiện của phần so sánh nhóm (dữ liệu điền tự động từ bảng)

# %%
def diff_text(g, crop, var, nhom):
    t = group_tabs[g]
    r = t[(t.mat_hang == pc.CROP_VI[crop]) & (t.bien == var) & (t.nhom == nhom)].iloc[0]
    return r, (f"{r['mean']:.2f}% vs {r['mean'] - r.chenh_vs_tham_chieu:.2f}% ({r.nhom_tham_chieu}); chênh "
               f"{r.chenh_vs_tham_chieu:+.2f} điểm %, CI95 [{r.chenh_CI95_lo:+.2f}; {r.chenh_CI95_hi:+.2f}]")

r_pol, txt_pol = diff_text("season", "corn", "absr_pct", "Thụ phấn (T7)")
r_hv, txt_hv = diff_text("season", "coffee", "absr_pct", "Thu hoạch (T5–T8)")
r_vh_cf, txt_vh_cf = diff_text("vol_regime", "coffee", "absr_pct", "Cao")
r_vh_cn, txt_vh_cn = diff_text("vol_regime", "corn", "absr_pct", "Cao")
ci_excl0 = lambda r: (r.chenh_CI95_lo > 0) or (r.chenh_CI95_hi < 0)

season_r = group_tabs["season"][group_tabs["season"].bien == "r_pct"]
season_r_sig = season_r[(season_r.chenh_CI95_lo > 0) | (season_r.chenh_CI95_hi < 0)]
enso = group_tabs["enso_phase"]
enso_sig = enso[(enso.chenh_CI95_lo > 0) | (enso.chenh_CI95_hi < 0)]
moist = group_tabs["moisture"]
moist_sig = moist[(moist.chenh_CI95_lo > 0) | (moist.chenh_CI95_hi < 0)]

findings += [
    dict(ID="F05", cau_hoi="CH2a", bien_nhom="Ngô: |r| theo mùa vụ",
         phat_hien=f"|r| tuần kế tiếp ở giai đoạn thụ phấn (T7) {txt_pol}" +
                   (" — CI không chứa 0" if ci_excl0(r_pol) else " — CI chứa 0"),
         bang_chung="tables/02_nhom_season.csv; H06", ho_tro_thong_ke="CI95 block bootstrap (khối 10 tuần); kiểm định chính thức ở ANOVA A1",
         loai="Mô tả có CI (kiểm định ở NB05)", do_tin_cay="Trung bình" if ci_excl0(r_pol) else "Thấp",
         han_che="Thụ phấn chỉ 1 tháng/năm (n nhỏ hơn); nhiều so sánh nhóm", buoc_tiep="ANOVA A1 + HAC + độ nhạy",
         du_lieu="corn_weekly", n=str(int(r_pol.n))),
    dict(ID="F06", cau_hoi="CH2a", bien_nhom="Cà phê: |r| theo mùa vụ",
         phat_hien=f"|r| ở mùa thu hoạch/đông Brazil (T5–T8) {txt_hv}" + (" — CI không chứa 0" if ci_excl0(r_hv) else " — CI chứa 0"),
         bang_chung="tables/02_nhom_season.csv; H06", ho_tro_thong_ke="CI95 block bootstrap; ANOVA A1",
         loai="Mô tả có CI (kiểm định ở NB05)", do_tin_cay="Trung bình" if ci_excl0(r_hv) else "Thấp",
         han_che="T5–T8 gộp thu hoạch và mùa sương giá; nhiều so sánh", buoc_tiep="ANOVA A1",
         du_lieu="coffee_weekly", n=str(int(r_hv.n))),
    dict(ID="F07", cau_hoi="CH2a", bien_nhom="r theo mùa vụ (cả hai)",
         phat_hien=(f"Không nhóm mùa vụ nào có chênh lệch trung bình r so với 'Ngoài vụ' với CI95 loại trừ 0"
                    if season_r_sig.empty else
                    f"{len(season_r_sig)} nhóm có CI95 chênh lệch r loại trừ 0: " +
                    "; ".join(f"{x.mat_hang} {x.nhom} {x.chenh_vs_tham_chieu:+.2f} [{x.chenh_CI95_lo:+.2f}; {x.chenh_CI95_hi:+.2f}]"
                              for _, x in season_r_sig.iterrows())),
         bang_chung="tables/02_nhom_season.csv", ho_tro_thong_ke="CI95 block bootstrap", loai="Mô tả có CI",
         do_tin_cay="Trung bình", han_che="Chưa hiệu chỉnh nhiều so sánh ở bước này", buoc_tiep="ANOVA A1 (r)",
         du_lieu="weekly", n="1167 mỗi mặt hàng"),
    dict(ID="F08", cau_hoi="CH2b", bien_nhom="|r| theo chế độ biến động",
         phat_hien=f"|r| tuần kế tiếp tăng theo chế độ biến động tại t. Cà phê nhóm Cao: {txt_vh_cf}. Ngô nhóm Cao: {txt_vh_cn}",
         bang_chung="tables/02_nhom_vol_regime.csv; H07", ho_tro_thong_ke="CI95 block bootstrap; ANOVA A3",
         loai="Mô tả có CI (kiểm định ở NB05)", do_tin_cay="Cao" if ci_excl0(r_vh_cf) and ci_excl0(r_vh_cn) else "Trung bình",
         han_che="Nhóm theo hạng mở rộng: giai đoạn đầu so với lịch sử ngắn", buoc_tiep="Kiểm tra với ngưỡng cố định (02_nhom_do_nhay_nguong.csv)",
         du_lieu="weekly", n=f"{int(r_vh_cf.n)} / {int(r_vh_cn.n)} (nhóm Cao)"),
    dict(ID="F09", cau_hoi="CH2b", bien_nhom="target_binary × chế độ biến động",
         phat_hien="; ".join(f"{r.mat_hang}: Cramér's V = {r.cramers_v:.3f}, χ² p = {r.p_chi2:.4f}, logit-HAC p = {r.p_logit_HAC:.4f}"
                             for _, r in ct.iterrows()),
         bang_chung="tables/02_target_theo_che_do_bien_dong.csv", ho_tro_thong_ke="Chi-square; logit với HAC",
         loai="Đã kiểm định", do_tin_cay="Trung bình",
         han_che="Ngưỡng nhãn khác nhau giữa hai mặt hàng (2,5% vs 1,5%) nên không so sánh mức tỷ lệ chéo mặt hàng",
         buoc_tiep="—", du_lieu="weekly", n=" / ".join(str(int(x)) for x in ct.n)),
    dict(ID="F10", cau_hoi="CH2c", bien_nhom="ENSO",
         phat_hien=("Không có chênh lệch r hoặc |r| giữa các pha ENSO với CI95 loại trừ 0" if enso_sig.empty else
                    "Chênh lệch có CI95 loại trừ 0: " + "; ".join(
                        f"{x.mat_hang} {x.bien} {x.nhom} {x.chenh_vs_tham_chieu:+.2f} [{x.chenh_CI95_lo:+.2f}; {x.chenh_CI95_hi:+.2f}]"
                        for _, x in enso_sig.iterrows())),
         bang_chung="tables/02_nhom_enso_phase.csv; H08", ho_tro_thong_ke="CI95 block bootstrap; ANOVA A2",
         loai="Mô tả có CI (kiểm định ở NB05)", do_tin_cay="Thấp–trung bình",
         han_che="Chỉ khoảng 17 đợt ENSO trong 22 năm: các tuần cùng pha rất phụ thuộc nhau", buoc_tiep="ANOVA A2",
         du_lieu="weekly", n="1167 mỗi mặt hàng"),
    dict(ID="F11", cau_hoi="CH2c", bien_nhom="Độ ẩm vùng trồng",
         phat_hien=("Không có chênh lệch r hoặc |r| giữa nhóm độ ẩm với CI95 loại trừ 0" if moist_sig.empty else
                    "Chênh lệch có CI95 loại trừ 0: " + "; ".join(
                        f"{x.mat_hang} {x.bien} {x.nhom} {x.chenh_vs_tham_chieu:+.2f} [{x.chenh_CI95_lo:+.2f}; {x.chenh_CI95_hi:+.2f}]"
                        for _, x in moist_sig.iterrows())),
         bang_chung="tables/02_nhom_moisture.csv; H09", ho_tro_thong_ke="CI95 block bootstrap",
         loai="Mô tả có CI", do_tin_cay="Thấp–trung bình",
         han_che="Độ ẩm trung bình 5 vùng; reanalysis có hiệu chỉnh hồi tố; nhiều so sánh",
         buoc_tiep="Phân tích hai biến (NB03)", du_lieu="weekly", n="1116 mỗi mặt hàng (sau 51 tuần đầu)"),
]
pd.DataFrame(findings).to_csv(pc.OUT / "findings_02.csv", index=False)
pd.DataFrame(findings)[["ID", "phat_hien"]]
