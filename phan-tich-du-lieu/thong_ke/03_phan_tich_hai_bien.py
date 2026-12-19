# %% [markdown]
# # 03 — Phân tích hai biến (Bivariate Analysis)
#
# **Câu hỏi (CH3, phần hai biến):** Biến nào đo được tại t có liên hệ thống kê với lợi suất r và độ lớn biến động |r|
# của tuần kế tiếp? Liên hệ có còn sau hiệu chỉnh nhiều phép thử, có bền với phụ thuộc thời gian, có ổn định theo thời kỳ?
#
# **Thiết kế:**
# * **Chọn cặp biến có chủ đích, không quét mọi tổ hợp.** 19 biến giải thích (`pc.SELECTED_X`) thuộc 6 nhóm, mỗi biến đại diện
#   một cơ chế có cơ sở: động lượng/đảo chiều giá (`ret_2w`, `ret_3m`, `px_z_1y`), tụ cụm biến động (`volatility_20d`),
#   thanh khoản (`volume_ratio`), cú sốc thời tiết vùng trồng (dị thường mưa, cân bằng nước, nhiệt, ngày sương giá, ngày nóng),
#   tỷ giá/lạm phát/khẩu vị rủi ro (USD/BRL, CPI, VIX), vị thế đầu cơ (COT), khí hậu (ENSO), liên thị trường (USD index, dầu).
#   Tất cả là biến **dừng hoặc tỷ lệ/z-score** (NB01 mục 10) nên tránh tương quan giả do hai chuỗi cùng xu hướng.
# * **Hai loại quan hệ được tách bạch:** (a) quan hệ **dự báo trong mẫu**: X tại t với r, |r| của tuần t→t+1;
#   (b) quan hệ **đồng thời**: lợi suất tuần t−1→t của mặt hàng với lợi suất cùng tuần của tỷ giá/thị trường khác.
#   Không quan hệ nào được diễn giải là nhân quả.
# * **Thống kê:** Spearman ρ (bền với ngoại lai, bắt được quan hệ đơn điệu phi tuyến) + Pearson; p-value chính lấy từ
#   hồi quy y ~ z(x) với **sai số chuẩn HAC Newey–West** (bền với tự tương quan và phương sai thay đổi); CI95 của ρ bằng
#   **block bootstrap**; hiệu chỉnh **Benjamini–Hochberg (FDR 5%)** trên toàn bộ họ kiểm định; ổn định: ρ ở 2 nửa mẫu.
# * **Độ nhạy:** daily (HAC, lag ≥ 14 vì cửa sổ 7 phiên chồng lấn) và weekly đã lọc `eval_exclude`.

# %%
import sys
from pathlib import Path
here = Path.cwd().resolve()
sys.path.insert(0, str(next(p for p in [here, *here.parents, here / "phan-tich-du-lieu" / "thong_ke"]
                            if (p / "pda_common.py").exists())))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import spearmanr, pearsonr, rankdata
import pda_common as pc

COL = pc.set_style()
pd.set_option("display.width", 220, "display.max_columns", 30)
data = pc.load_all()
findings = []

# %%
def bivariate(df, x, y, lags, B=1000, seed=pc.SEED):
    d = df[[x, y, "Date"]].dropna()
    n = len(d)
    rho, p_s = spearmanr(d[x], d[y])
    pr, p_p = pearsonr(d[x], d[y])
    z = (d[x] - d[x].mean()) / d[x].std()
    m = sm.OLS(d[y].values, sm.add_constant(z.values)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    # CI95 của Spearman bằng block bootstrap trên hạng (xấp xỉ: hạng tính một lần trên toàn mẫu)
    rx, ry = rankdata(d[x]), rankdata(d[y])
    rng = np.random.default_rng(seed)
    blk = pc.block_len(n, 1 if lags < 10 else 7)
    bs = []
    for _ in range(B):
        i = pc.block_bootstrap_idx(n, blk, rng)
        bs.append(np.corrcoef(rx[i], ry[i])[0, 1])
    half = n // 2
    rho1 = spearmanr(d[x].iloc[:half], d[y].iloc[:half])[0]
    rho2 = spearmanr(d[x].iloc[half:], d[y].iloc[half:])[0]
    return {"n": n, "spearman_rho": rho, "rho_CI95_lo": np.percentile(bs, 2.5), "rho_CI95_hi": np.percentile(bs, 97.5),
            "p_spearman_naive": p_s, "pearson_r": pr, "p_pearson_naive": p_p,
            "beta_1sd": m.params[1], "t_HAC": m.tvalues[1], "p_HAC": m.pvalues[1], "R2": m.rsquared,
            "rho_nua_dau": rho1, "rho_nua_sau": rho2, "cung_dau_2_nua": bool(np.sign(rho1) == np.sign(rho2)),
            "nua_dau_den": str(d["Date"].iloc[half - 1].date())}

def run_family(datasets, ys, tag):
    rows = []
    for name in datasets:
        df = data[name] if isinstance(name, str) else name[1]
        nm = name if isinstance(name, str) else name[0]
        h = pc.HORIZON[nm.split("_")[1]]
        lags = pc.nw_lags(len(df), h)
        for grp, cols in pc.selected_x(df).items():
            for x in cols:
                for y in ys:
                    rows.append({"dataset": nm, "nhom_bien": grp, "X": x, "X_mo_ta": pc.X_LABEL.get(x, x), "Y": y,
                                 "HAC_lags": lags, **bivariate(df, x, y, lags)})
    out = pd.DataFrame(rows)
    out["p_HAC_BH"] = pc.bh_fdr(out["p_HAC"])
    out["p_spearman_BH"] = pc.bh_fdr(out["p_spearman_naive"])
    out["co_y_nghia_FDR5"] = out["p_HAC_BH"] < 0.05
    out["mau"] = tag
    return out

# %% [markdown]
# ## 1. Mẫu chính: weekly, toàn bộ dòng — 2 mặt hàng × biến giải thích × {r, |r|}

# %%
main = run_family(["coffee_weekly", "corn_weekly"], ["r_pct", "absr_pct"], "weekly_day_du")
pc.save_table(main, "03_hai_bien_weekly")
print("Số phép kiểm định trong họ:", len(main))
cols = ["dataset", "X", "Y", "n", "spearman_rho", "rho_CI95_lo", "rho_CI95_hi", "p_spearman_naive",
        "t_HAC", "p_HAC", "p_HAC_BH", "R2", "rho_nua_dau", "rho_nua_sau", "co_y_nghia_FDR5"]
main.sort_values("p_HAC")[cols].head(25).round(4)

# %% [markdown]
# ## 2. Độ nhạy: daily (HAC lag ≥ 14) và weekly đã lọc `eval_exclude`

# %%
daily = run_family(["coffee_daily", "corn_daily"], ["r_pct", "absr_pct"], "daily_HAC")
filt = run_family([(n, data[n][~data[n]["eval_exclude"]].reset_index(drop=True)) for n in ["coffee_weekly", "corn_weekly"]],
                  ["r_pct", "absr_pct"], "weekly_loc_eval_exclude")
pc.save_table(daily, "03_hai_bien_daily")
pc.save_table(filt, "03_hai_bien_weekly_loc")

key = ["X", "Y", "crop"]
for t in (main, daily, filt):
    t["crop"] = t["dataset"].str.split("_").str[0]
cmp_ = main[key + ["spearman_rho", "p_HAC_BH"]].merge(
    daily[key + ["spearman_rho", "p_HAC_BH", "p_spearman_naive"]], on=key, suffixes=("_weekly", "_daily")).merge(
    filt[key + ["spearman_rho", "p_HAC_BH"]].rename(columns={"spearman_rho": "spearman_rho_loc", "p_HAC_BH": "p_HAC_BH_loc"}), on=key)
cmp_["daily_naive_sig_nhung_HAC_khong"] = (cmp_.p_spearman_naive < 0.05) & (cmp_.p_HAC_BH_daily >= 0.05)
cmp_["ket_luan_on_dinh_3_mau"] = ((cmp_.p_HAC_BH_weekly < 0.05) & (cmp_.p_HAC_BH_daily < 0.05) & (cmp_.p_HAC_BH_loc < 0.05)
                                  & (np.sign(cmp_.spearman_rho_weekly) == np.sign(cmp_.spearman_rho_daily))
                                  & (np.sign(cmp_.spearman_rho_weekly) == np.sign(cmp_.spearman_rho_loc)))
pc.save_table(cmp_, "03_hai_bien_so_sanh_do_nhay")
print("Số cặp daily có p Spearman thường < 0,05 nhưng KHÔNG còn ý nghĩa sau HAC+FDR:", int(cmp_.daily_naive_sig_nhung_HAC_khong.sum()),
      "/", len(cmp_))
cmp_[cmp_.ket_luan_on_dinh_3_mau | (cmp_.p_HAC_BH_weekly < 0.05)].round(4)

# %% [markdown]
# Trên daily, p-value Spearman thông thường coi 5.600 dòng là độc lập trong khi cỡ mẫu hiệu dụng chỉ khoảng n/7; dòng trên
# cho biết bao nhiêu cặp sẽ bị kết luận "có ý nghĩa" sai nếu bỏ qua chồng lấn và đa kiểm định.

# %% [markdown]
# ## 3. Biểu đồ rừng (forest plot) của Spearman ρ — mẫu chính

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 7.2), sharey=True)
order = [x for g in pc.SELECTED_X.values() for x in g]
for ax, y, ttl in zip(axes, ["r_pct", "absr_pct"], ["Y = lợi suất r tuần kế tiếp", "Y = độ lớn |r| tuần kế tiếp"]):
    for k, crop in enumerate(("coffee", "corn")):
        t = main[(main.Y == y) & (main.crop == crop)].set_index("X")
        xs = [x for x in order if x in t.index]
        ypos = np.array([order.index(x) for x in xs]) + (k - 0.5) * 0.3
        tt = t.loc[xs]
        sig = tt.co_y_nghia_FDR5.values
        ax.errorbar(tt.spearman_rho, ypos, xerr=[tt.spearman_rho - tt.rho_CI95_lo, tt.rho_CI95_hi - tt.spearman_rho],
                    fmt="none", ecolor=COL[crop], alpha=0.6, lw=1)
        ax.scatter(tt.spearman_rho[~sig], ypos[~sig], facecolors="white", edgecolors=COL[crop], s=22, zorder=3)
        ax.scatter(tt.spearman_rho[sig], ypos[sig], color=COL[crop], s=26, zorder=3,
                   label=f"{pc.CROP_VI[crop]} (tô đặc: q_BH < 0,05)")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_title(ttl)
    ax.set_xlabel("Spearman ρ (CI95 block bootstrap)")
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels([pc.X_LABEL[x] for x in order], fontsize=8)
axes[0].invert_yaxis()
axes[1].legend(loc="lower right", fontsize=8)
fig.suptitle("Hình 10. Liên hệ hai biến giữa các yếu tố tại t và lợi suất / biến động tuần kế tiếp (weekly 2004–2026)", y=1.0)
fig.text(0, -0.03, f"n ≈ {int(main.n.median())} tuần mỗi cặp. q_BH: p-value HAC Newey–West sau hiệu chỉnh Benjamini–Hochberg "
         f"trên {len(main)} phép kiểm định.\nBiến nào không có trong một dataset thì được bỏ qua. " + pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H10_forest_hai_bien")
plt.show()

# %% [markdown]
# ## 4. Các cặp tiêu biểu: biểu đồ phân tán với đường LOWESS

# %%
from statsmodels.nonparametric.smoothers_lowess import lowess
best_r = main[main.Y == "r_pct"].sort_values("p_HAC").iloc[0]
pairs = [("coffee_weekly", "volatility_20d", "absr_pct"), ("corn_weekly", "volatility_20d", "absr_pct"),
         (best_r.dataset, best_r.X, "r_pct")]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
for ax, (nm, x, y) in zip(axes, pairs):
    df = data[nm]
    crop = nm.split("_")[0]
    xv = df[x] * (100 if x == "volatility_20d" else 1)
    ax.scatter(xv, df[y], s=5, alpha=0.35, color=COL[crop])
    lw = lowess(df[y], xv, frac=0.3)
    ax.plot(lw[:, 0], lw[:, 1], color=COL["accent"], lw=2, label="LOWESS (frac=0,3)")
    r = main[(main.dataset == nm) & (main.X == x) & (main.Y == y)].iloc[0]
    ax.set_title(f"{pc.CROP_VI[crop]}: ρ = {r.spearman_rho:.3f}, q_BH = {r.p_HAC_BH:.3g}", fontsize=10)
    ax.set_xlabel(pc.X_LABEL[x] + (" (%)" if x == "volatility_20d" else ""))
    ax.set_ylabel({"r_pct": "r tuần kế tiếp (%)", "absr_pct": "|r| tuần kế tiếp (%)"}[y])
    ax.legend(fontsize=7.5)
fig.suptitle("Hình 11. Cặp biến tiêu biểu: biến động quá khứ – biến động tuần sau (tụ cụm) và cặp mạnh nhất với lợi suất r", y=1.03)
fig.text(0, -0.05, f"n = {len(data['coffee_weekly'])} tuần mỗi mặt hàng. " + pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H11_phan_tan_cap_tieu_bieu")
plt.show()

# %% [markdown]
# ## 5. Ổn định theo thời gian: tương quan Spearman trượt 3 năm

# %%
fig, ax = plt.subplots(figsize=(10, 3.4))
win = 156
for nm, x, y, ls in [("coffee_weekly", "volatility_20d", "absr_pct", "-"), ("corn_weekly", "volatility_20d", "absr_pct", "-"),
                     (best_r.dataset, best_r.X, "r_pct", "--")]:
    df = data[nm]
    rc = [spearmanr(df[x].iloc[i - win:i], df[y].iloc[i - win:i])[0] if i >= win else np.nan for i in range(len(df))]
    ax.plot(df.Date, rc, ls=ls, color=COL[nm.split("_")[0]], label=f"{pc.CROP_VI[nm.split('_')[0]]}: {x} ~ {y}")
ax.axhline(0, color="grey", lw=0.8)
ax.set_ylabel(f"Spearman ρ trượt {win} tuần")
ax.set_title("Hình 12. Độ ổn định theo thời gian của các liên hệ tiêu biểu (cửa sổ 3 năm)")
ax.legend(fontsize=8)
fig.text(0, -0.08, "Mỗi điểm dùng 156 tuần trước đó. " + pc.SOURCE_NOTE, fontsize=8)
pc.save_fig(fig, "H12_on_dinh_tuong_quan")
plt.show()

# %% [markdown]
# ## 6. Quan hệ theo độ trễ (time-series): tương quan chéo thời tiết → lợi suất các tuần sau
# corr(X_t, r_{t+k}), k = 0…26 tuần (r_t đã là lợi suất tuần t→t+1). Vì r gần như không tự tương quan (NB01), dải
# ±1,96/√n là xấp xỉ hợp lý cho từng độ trễ; nhưng có 27 độ trễ × nhiều biến nên vài điểm vượt dải là kỳ vọng do ngẫu nhiên.

# %%
ccf_vars = {"coffee": ["water_balance_anom_90d", "frost_risk_days_30d", "temp_max_anom_7d"],
            "corn": ["water_balance_anom_90d", "heat_days_30d", "temp_max_anom_7d"]}
ccf_rows = []
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for ax, crop in zip(axes, ("coffee", "corn")):
    df = data[f"{crop}_weekly"]
    n = len(df)
    for x in ccf_vars[crop]:
        vals = [spearmanr(df[x].iloc[:n - k], df["r_pct"].iloc[k:])[0] for k in range(27)]
        ccf_rows += [{"crop": crop, "X": x, "k_tuan": k, "spearman": v} for k, v in enumerate(vals)]
        ax.plot(range(27), vals, marker=".", label=pc.X_LABEL[x])
    ax.axhspan(-1.96 / np.sqrt(n), 1.96 / np.sqrt(n), color="grey", alpha=0.15)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title(pc.CROP_VI[crop]); ax.set_xlabel("Độ trễ k (tuần): X_t với r_{t+k}"); ax.set_ylabel("Spearman ρ")
    ax.legend(fontsize=7)
fig.suptitle("Hình 13. Tương quan chéo theo độ trễ giữa biến thời tiết và lợi suất các tuần sau", y=1.03)
fig.text(0, -0.06, f"n ≈ {n} tuần. Vùng xám: ±1,96/√n (chưa hiệu chỉnh nhiều độ trễ). " + pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H13_tuong_quan_cheo_thoi_tiet")
plt.show()
ccf = pd.DataFrame(ccf_rows)
ccf["vuot_dai_95"] = ccf.spearman.abs() > 1.96 / np.sqrt(len(data["coffee_weekly"]))
pc.save_table(ccf, "03_tuong_quan_cheo")
ccf_summary = ccf.groupby(["crop", "X"]).agg(so_do_tre=("k_tuan", "size"), so_vuot_dai=("vuot_dai_95", "sum"),
                                             max_abs_rho=("spearman", lambda s: s.abs().max())).reset_index()
ccf_summary["ky_vong_vuot_do_ngau_nhien"] = ccf_summary.so_do_tre * 0.05
ccf_summary

# %% [markdown]
# ## 7. Quan hệ đồng thời: lợi suất tuần t−1→t của mặt hàng với tỷ giá và thị trường liên quan

# %%
con_rows = []
for crop in ("coffee", "corn"):
    df = data[f"{crop}_weekly"].copy()
    df["ret_1w"] = np.log(df["Close_rolladj"]).diff() * 100
    df["usd_brl_ret_1w"] = np.log(df["usd_Close"]).diff() * 100
    pairs_c = ["usd_brl_ret_1w", "xa_dxy_ret_5d", "xa_oil_ret_5d", "xa_spx_ret_5d"] + (["xa_sugar_ret_5d"] if crop == "coffee" else [])
    for x in pairs_c:
        b = bivariate(df, x, "ret_1w", pc.nw_lags(len(df)), B=1000)
        con_rows.append({"crop": crop, "X (cùng tuần)": x, "Y": "lợi suất tuần t−1→t", **b})
con = pd.DataFrame(con_rows)
con["p_HAC_BH"] = pc.bh_fdr(con["p_HAC"])
pc.save_table(con, "03_quan_he_dong_thoi")
con[["crop", "X (cùng tuần)", "n", "spearman_rho", "rho_CI95_lo", "rho_CI95_hi", "p_HAC_BH", "rho_nua_dau", "rho_nua_sau"]].round(4)

# %% [markdown]
# `xa_*_ret_5d` là lợi suất 5 ngày tính đến phiên trước t (pipeline dời 1 ngày để tránh dùng giá đóng cửa muộn hơn), nên đây là
# quan hệ **gần đồng thời**. Quan hệ đồng thời chỉ mô tả "cùng biến động", **không** cho phép dự báo vì X chưa biết trước r.

# %% [markdown]
# ## 8. Ghi nhận phát hiện

# %%
def fmt(r):
    return (f"ρ = {r.spearman_rho:+.3f} (CI95 [{r.rho_CI95_lo:+.3f}; {r.rho_CI95_hi:+.3f}]), "
            f"p_HAC = {r.p_HAC:.2g}, q_BH = {r.p_HAC_BH:.2g}, ρ nửa đầu/nửa sau = {r.rho_nua_dau:+.3f}/{r.rho_nua_sau:+.3f}")

sig_r = main[(main.Y == "r_pct") & main.co_y_nghia_FDR5]
sig_a = main[(main.Y == "absr_pct") & main.co_y_nghia_FDR5]
max_abs_r = main[main.Y == "r_pct"].spearman_rho.abs().max()
vcf = main[(main.dataset == "coffee_weekly") & (main.X == "volatility_20d") & (main.Y == "absr_pct")].iloc[0]
vcn = main[(main.dataset == "corn_weekly") & (main.X == "volatility_20d") & (main.Y == "absr_pct")].iloc[0]
usd_cf = con[(con.crop == "coffee") & (con["X (cùng tuần)"] == "usd_brl_ret_1w")].iloc[0]
n_naive = int(cmp_.daily_naive_sig_nhung_HAC_khong.sum())
stable3 = cmp_[cmp_.ket_luan_on_dinh_3_mau]

findings += [
    dict(ID="F12", cau_hoi="CH3", bien_nhom="19 biến × r tuần kế tiếp",
         phat_hien=(f"Sau HAC + BH-FDR, {len(sig_r)}/{(main.Y=='r_pct').sum()} cặp với r có ý nghĩa; |ρ| lớn nhất chỉ {max_abs_r:.3f}. "
                    + ("Các cặp có ý nghĩa: " + "; ".join(f"{x.crop} {x.X}: {fmt(x)}" for _, x in sig_r.iterrows()) if len(sig_r) else
                       "Không có cặp nào có ý nghĩa.")),
         bang_chung="tables/03_hai_bien_weekly.csv; H10", ho_tro_thong_ke="Spearman + hồi quy HAC Newey–West, BH-FDR 5%",
         loai="Đã kiểm định", do_tin_cay="Cao (đối với kết luận liên hệ yếu)",
         han_che="Chỉ kiểm tra quan hệ đơn điệu từng cặp; không loại trừ quan hệ có điều kiện",
         buoc_tiep="Kiểm tra đa biến (NB04)", du_lieu="weekly", n=f"≈{int(main.n.median())} mỗi cặp"),
    dict(ID="F13", cau_hoi="CH3", bien_nhom="volatility_20d × |r|",
         phat_hien=f"Biến động tụ cụm: biến động 20 phiên tại t liên hệ dương với |r| tuần kế tiếp. Cà phê {fmt(vcf)}. Ngô {fmt(vcn)}",
         bang_chung="tables/03_hai_bien_weekly.csv; H10, H11, H12", ho_tro_thong_ke="Spearman, HAC, BH-FDR; ổn định 2 nửa mẫu",
         loai="Đã kiểm định", do_tin_cay="Cao",
         han_che="Liên hệ dự báo về độ lớn, không về hướng; độ mạnh thay đổi theo thời kỳ (H12)", buoc_tiep="Kiểm soát đa biến (NB04), ANOVA A3",
         du_lieu="weekly", n=f"{int(vcf.n)} / {int(vcn.n)}"),
    dict(ID="F14", cau_hoi="CH3", bien_nhom="Các biến có liên hệ với |r| (ngoài volatility_20d)",
         phat_hien="; ".join(f"{x.crop} {x.X}: ρ = {x.spearman_rho:+.3f}, q = {x.p_HAC_BH:.2g}"
                             for _, x in sig_a[sig_a.X != "volatility_20d"].sort_values("p_HAC").iterrows()) or "Không có",
         bang_chung="tables/03_hai_bien_weekly.csv", ho_tro_thong_ke="HAC + BH-FDR", loai="Đã kiểm định",
         do_tin_cay="Trung bình", han_che="Nhiều biến tương quan với nhau và với volatility_20d → có thể trùng thông tin",
         buoc_tiep="Hồi quy đa biến + VIF (NB04)", du_lieu="weekly", n="≈1100–1167"),
    dict(ID="F15", cau_hoi="CH3", bien_nhom="Độ nhạy daily / lọc eval_exclude",
         phat_hien=(f"{n_naive}/{len(cmp_)} cặp daily có p Spearman thông thường < 0,05 nhưng không còn ý nghĩa sau HAC+FDR. "
                    f"{len(stable3)} cặp có ý nghĩa và cùng dấu ở cả 3 mẫu (weekly, daily, weekly đã lọc): "
                    + ("; ".join(f"{x.crop} {x.X}→{x.Y}" for _, x in stable3.iterrows()) or "không có")),
         bang_chung="tables/03_hai_bien_so_sanh_do_nhay.csv", ho_tro_thong_ke="So sánh 3 mẫu", loai="Phân tích độ nhạy",
         do_tin_cay="Cao", han_che="Daily và weekly cùng nguồn — không phải bằng chứng độc lập",
         buoc_tiep="—", du_lieu="daily + weekly", n="—"),
    dict(ID="F16", cau_hoi="CH3", bien_nhom="Thời tiết theo độ trễ 0–26 tuần",
         phat_hien="; ".join(f"{x.crop} {x.X}: {int(x.so_vuot_dai)}/{x.so_do_tre} độ trễ vượt dải 95% (kỳ vọng ngẫu nhiên ≈ {x.ky_vong_vuot_do_ngau_nhien:.1f}), |ρ| max {x.max_abs_rho:.3f}"
                             for _, x in ccf_summary.iterrows()),
         bang_chung="tables/03_tuong_quan_cheo.csv; H13", ho_tro_thong_ke="CCF Spearman, dải ±1,96/√n",
         loai="Mô tả (chưa hiệu chỉnh nhiều độ trễ)", do_tin_cay="Thấp",
         han_che="27 độ trễ × 3 biến; thời tiết là trung bình 5 vùng", buoc_tiep="—", du_lieu="weekly", n="≈1140–1167"),
    dict(ID="F17", cau_hoi="CH3", bien_nhom="Quan hệ đồng thời với USD/BRL",
         phat_hien=f"Lợi suất tuần của cà phê và USD/BRL cùng tuần có liên hệ âm: {fmt(usd_cf)} (BRL mất giá đi cùng giá cà phê USD giảm). "
                   + "; ".join(f"{x.crop} {x['X (cùng tuần)']}: ρ = {x.spearman_rho:+.3f}, q = {x.p_HAC_BH:.2g}"
                               for _, x in con[con.p_HAC_BH < 0.05].iterrows() if not (x.crop == 'coffee' and x['X (cùng tuần)'] == 'usd_brl_ret_1w')),
         bang_chung="tables/03_quan_he_dong_thoi.csv", ho_tro_thong_ke="Spearman + HAC + BH-FDR", loai="Đã kiểm định (đồng thời)",
         do_tin_cay="Cao", han_che="Quan hệ đồng thời — không dùng để dự báo; không xác định chiều nhân quả",
         buoc_tiep="—", du_lieu="weekly", n=str(int(usd_cf.n))),
]
pd.DataFrame(findings).to_csv(pc.OUT / "findings_03.csv", index=False)
pd.DataFrame(findings)[["ID", "phat_hien"]]
