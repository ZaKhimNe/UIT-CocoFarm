# %% [markdown]
# # 05 — ANOVA và kiểm định giả thuyết
#
# **Ba bài toán (gắn với CH2a–CH2c):**
#
# | Bài | Biến phụ thuộc | Nhân tố | Mặt hàng | Ý nghĩa thực tiễn |
# |---|---|---|---|---|
# | A1 | r và \|r\| tuần kế tiếp | Giai đoạn mùa vụ | Cà phê, ngô | Rủi ro giá có tập trung vào giai đoạn nông vụ nhạy cảm (ra hoa, thụ phấn) không |
# | A2 | r và \|r\| tuần kế tiếp | Pha ENSO (ONI ±0,5) | Cà phê, ngô | Trạng thái khí hậu toàn cầu có đi kèm khác biệt lợi suất/biến động không |
# | A3 | \|r\| tuần kế tiếp | Mùa vụ × chế độ biến động (two-way) | Cà phê, ngô | Mùa vụ còn khác biệt khi đã tính tới biến động hiện tại không; có tương tác không |
#
# `target_binary` **không** dùng ANOVA (biến nhị phân); tỷ lệ tăng mạnh theo nhóm đã được kiểm định bằng chi-bình phương và
# logit-HAC ở NB02.
#
# **Vì sao không dừng ở ANOVA cổ điển.** ANOVA giả định quan sát độc lập, phần dư chuẩn, phương sai đồng nhất. Với lợi suất tuần:
# * r gần như không tự tương quan, nhưng **|r| tụ cụm** (NB01) → độc lập bị vi phạm; ENSO kéo dài nhiều tháng nên các tuần cùng pha
#   phụ thuộc nhau.
# * Phân phối đuôi dày, |r| lệch phải → phần dư không chuẩn (với n ≈ 1.100 tuần, định lý giới hạn trung tâm giảm nhẹ vấn đề này
#   cho trung bình, nên không dùng Shapiro–Wilk làm tiêu chí duy nhất).
# * Phương sai khác nhau giữa nhóm (kiểm tra Brown–Forsythe).
#
# Vì vậy mỗi bài báo cáo **bốn lớp**, phân biệt rõ cái gì xử lý vấn đề gì:
# 1. ANOVA F cổ điển — tham chiếu, kèm η², ω².
# 2. **Welch ANOVA** + Games–Howell — xử lý **phương sai không đồng nhất** (không xử lý phụ thuộc thời gian).
# 3. **Kruskal–Wallis** + ε² — bền với phân phối lệch/ngoại lai, nhưng kiểm định khác biệt phân phối (không riêng trung bình)
#    và vẫn giả định độc lập.
# 4. **Kiểm định chính: hồi quy với biến giả + sai số chuẩn HAC Newey–West (Wald)** — xử lý **cả** phương sai thay đổi và
#    **tự tương quan**; kèm **CI block bootstrap** cho chênh lệch nhóm. Kết luận dựa trên lớp 4, sau hiệu chỉnh BH trên toàn họ.
#
# Mức ý nghĩa α = 0,05.

# %%
import sys
from pathlib import Path
here = Path.cwd().resolve()
sys.path.insert(0, str(next(p for p in [here, *here.parents, here / "phan-tich-du-lieu" / "thong_ke"]
                            if (p / "pda_common.py").exists())))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from scipy import stats
import pingouin as pg
import pda_common as pc

COL = pc.set_style()
pd.set_option("display.width", 220, "display.max_columns", 40)
data = pc.load_all()

def add_groups(df):
    df = df.copy()
    df["season"] = pc.season_group(df)
    df["enso_phase"] = pc.enso_phase(df)
    df["enso_phase_1"] = pc.enso_phase(df, thr=1.0)
    df["vol_regime"] = pc.vol_regime(df)
    return df

W = {c: add_groups(data[f"{c}_weekly"]) for c in ("coffee", "corn")}
D = {c: add_groups(data[f"{c}_daily"]) for c in ("coffee", "corn")}
LAB = {"r_pct": "r", "absr_pct": "|r|"}

# %%
def hac_wald(df, y, g, lags):
    d = df[[y, g]].dropna().copy()
    d[g] = d[g].astype(str)
    ref = [c for c in df[g].cat.categories if c in set(d[g])][0]
    m = smf.ols(f"{y} ~ C({g}, Treatment(reference='{ref}'))", data=d).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    names = [n for n in m.params.index if n.startswith("C(")]
    w = m.wald_test(", ".join(f"{n} = 0" for n in names), scalar=True)
    return float(w.statistic), len(names), float(w.pvalue), m

def one_way(df, y, g, crop, label, lags=None, tag="chinh"):
    d = df[[y, g]].dropna().copy()
    cats = [c for c in df[g].cat.categories if (d[g] == c).any()]
    d[g] = pd.Categorical(d[g].astype(str), categories=cats)
    n, k = len(d), len(cats)
    lags = lags or pc.nw_lags(n)
    groups = [d.loc[d[g] == c, y].values for c in cats]
    # 1. cổ điển
    ols = smf.ols(f"{y} ~ C({g})", data=d).fit()
    a = anova_lm(ols, typ=2)
    F, pF = a.loc[f"C({g})", "F"], a.loc[f"C({g})", "PR(>F)"]
    # giả định
    resid = ols.resid.values
    bf = stats.levene(*groups, center="median")
    lb = acorr_ljungbox(resid, lags=[4], return_df=True).lb_pvalue.iloc[0]
    acf1 = pd.Series(resid).autocorr(1)
    acf1_abs = pd.Series(np.abs(resid)).autocorr(1)
    # 2. Welch
    wa = pg.welch_anova(data=d, dv=y, between=g)
    # 3. Kruskal–Wallis
    H, pH = stats.kruskal(*groups)
    # 4. HAC
    Wst, dfw, pW, _ = hac_wald(df, y, g, lags)
    sizes = [len(x) for x in groups]
    return {"bai": label, "mau": tag, "mat_hang": pc.CROP_VI[crop], "Y": LAB[y], "nhan_to": g, "N": n, "so_nhom": k,
            "n_nhom": " / ".join(f"{c}: {s}" for c, s in zip(cats, sizes)), "ty_le_lon_nho": max(sizes) / min(sizes),
            "mean_nhom": " / ".join(f"{x.mean():.3f}" for x in groups),
            "F_co_dien": F, "df1": k - 1, "df2": n - k, "p_F_co_dien": pF,
            "eta2": pc.eta_sq_from_f(F, k, n), "omega2": pc.omega_sq(F, k, n),
            "Welch_F": float(wa["F"].iloc[0]), "Welch_df2": float(wa["ddof2"].iloc[0]), "p_Welch": float(wa["p_unc"].iloc[0]) if "p_unc" in wa else float(wa["p-unc"].iloc[0]),
            "KW_H": H, "p_KW": pH, "epsilon2_KW": pc.epsilon_sq_kw(H, n),
            "HAC_Wald": Wst, "HAC_df": dfw, "p_HAC": pW, "HAC_lags": lags,
            "BrownForsythe_p": bf.pvalue, "LjungBox_p_lag4_phan_du": lb, "ACF1_phan_du": acf1, "ACF1_|phan_du|": acf1_abs,
            "DurbinWatson": durbin_watson(resid), "skew_phan_du": stats.skew(resid), "kurt_phan_du": stats.kurtosis(resid)}

# %% [markdown]
# ## 1. Thống kê mô tả theo nhóm (A1, A2)

# %%
desc_rows = []
for crop, df in W.items():
    for g in ["season", "enso_phase"]:
        for y in ["r_pct", "absr_pct"]:
            for c in df[g].cat.categories:
                s = df.loc[df[g] == c, y]
                if len(s):
                    d = pc.describe(s)
                    desc_rows.append({"mat_hang": pc.CROP_VI[crop], "nhan_to": g, "Y": LAB[y], "nhom": c,
                                      **{k: d[k] for k in ["n", "mean", "sd", "median", "iqr", "skew", "kurt"]}})
desc = pd.DataFrame(desc_rows)
pc.save_table(desc, "05_mo_ta_nhom_anova")
desc.round(3)

# %% [markdown]
# ## 2. A1 và A2 — ANOVA một nhân tố, bốn lớp kiểm định, mẫu chính (weekly, đầy đủ)

# %%
res = []
for crop, df in W.items():
    for g, label in [("season", "A1"), ("enso_phase", "A2")]:
        for y in ["r_pct", "absr_pct"]:
            res.append(one_way(df, y, g, crop, label))
one = pd.DataFrame(res)
cols = ["bai", "mat_hang", "Y", "N", "so_nhom", "F_co_dien", "p_F_co_dien", "omega2", "Welch_F", "p_Welch",
        "KW_H", "p_KW", "epsilon2_KW", "HAC_Wald", "HAC_df", "p_HAC", "BrownForsythe_p", "ACF1_|phan_du|"]
one[cols].round(4)

# %% [markdown]
# ### Kiểm tra giả định (đọc cùng bảng trên)
# * `BrownForsythe_p` < 0,05 → phương sai khác nhau giữa nhóm → Welch phù hợp hơn F cổ điển.
# * `ACF1_|phan_du|` > 0 rõ rệt → độ lớn phần dư tụ cụm → quan sát không độc lập → p-value cổ điển/Welch/KW có thể quá nhỏ;
#   **dùng p_HAC làm kiểm định chính**.
# * Độ lệch/kurtosis của phần dư (bảng đầy đủ trong `05_anova_mot_nhan_to.csv`): |r| lệch phải mạnh.

# %%
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
for j, (crop, y) in enumerate([("coffee", "r_pct"), ("coffee", "absr_pct"), ("corn", "r_pct"), ("corn", "absr_pct")]):
    df = W[crop]
    d = df[[y, "season"]].dropna()
    resid = smf.ols(f"{y} ~ C(season)", data=d.assign(season=d.season.astype(str))).fit().resid
    stats.probplot(resid, dist="norm", plot=axes[0, j])
    axes[0, j].get_lines()[0].set(markersize=2, color=COL[crop]); axes[0, j].get_lines()[1].set(color="grey")
    axes[0, j].set_title(f"{pc.CROP_VI[crop]} — {LAB[y]} ~ mùa vụ: Q–Q phần dư", fontsize=9)
    lags = np.arange(1, 13)
    axes[1, j].bar(lags - 0.2, [pd.Series(resid).autocorr(l) for l in lags], width=0.4, color=COL[crop], label="phần dư")
    axes[1, j].bar(lags + 0.2, [pd.Series(np.abs(resid)).autocorr(l) for l in lags], width=0.4, color=COL["neutral"], label="|phần dư|")
    axes[1, j].axhspan(-1.96 / np.sqrt(len(resid)), 1.96 / np.sqrt(len(resid)), color="grey", alpha=0.15)
    axes[1, j].set_title("ACF phần dư", fontsize=9); axes[1, j].set_xlabel("Độ trễ (tuần)")
axes[1, 0].legend(fontsize=7)
fig.suptitle("Hình 17. Chẩn đoán giả định ANOVA A1 (weekly): phần dư đuôi dày và |phần dư| tự tương quan", y=1.01)
fig.text(0, -0.03, "n = 1.167 tuần mỗi mặt hàng. " + pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H17_chan_doan_anova")
plt.show()

# %% [markdown]
# ## 3. Hậu kiểm (post-hoc)
# Games–Howell (không cần phương sai bằng nhau; vẫn giả định độc lập) và tương phản cặp bằng hồi quy HAC với hiệu chỉnh Holm
# (bền với tự tương quan). Thêm CI95 block bootstrap của chênh lệch so với nhóm tham chiếu.

# %%
post_rows = []
for crop, df in W.items():
    for g, label in [("season", "A1"), ("enso_phase", "A2")]:
        for y in ["r_pct", "absr_pct"]:
            d = df[[y, g]].dropna().copy()
            cats = [c for c in df[g].cat.categories if (d[g] == c).any()]
            d[g] = d[g].astype(str)
            gh = pg.pairwise_gameshowell(data=d, dv=y, between=g)
            # HAC pairwise
            hac_p = []
            for _, r in gh.iterrows():
                dd = d[d[g].isin([r.A, r.B])].copy()
                dd["is_B"] = (dd[g] == r.B).astype(float)
                m = sm.OLS(dd[y].values, sm.add_constant(dd["is_B"].values)).fit(cov_type="HAC", cov_kwds={"maxlags": pc.nw_lags(len(dd))})
                hac_p.append(m.pvalues[1])
            gh["p_HAC_cap"] = hac_p
            from statsmodels.stats.multitest import multipletests
            gh["p_HAC_Holm"] = multipletests(gh["p_HAC_cap"], method="holm")[1]
            for _, r in gh.iterrows():
                post_rows.append({"bai": label, "mat_hang": pc.CROP_VI[crop], "Y": LAB[y], "A": r.A, "B": r.B,
                                  "mean_A": r.mean_A if "mean_A" in r else r["mean(A)"], "mean_B": r.mean_B if "mean_B" in r else r["mean(B)"],
                                  "chenh_A_tru_B": r["diff"], "hedges_g": r["hedges"], "p_GamesHowell": r["pval"],
                                  "p_HAC_Holm": r.p_HAC_Holm})
post = pd.DataFrame(post_rows)
pc.save_table(post, "05_hau_kiem")
post[(post.p_GamesHowell < 0.05) | (post.p_HAC_Holm < 0.05)].round(4)

# %% [markdown]
# ## 4. A3 — ANOVA hai nhân tố: |r| ~ mùa vụ × chế độ biến động

# %%
def two_way(df, crop, tag="chinh", lags=None):
    d = df[["absr_pct", "season", "vol_regime"]].dropna().copy()
    d["season"], d["vol_regime"] = d.season.astype(str), d.vol_regime.astype(str)
    ref_s = [s for s in df.season.cat.categories if s in set(d.season)][0]
    f = (f"absr_pct ~ C(season, Treatment('{ref_s}')) * C(vol_regime, Treatment('Thấp'))")
    ols = smf.ols(f, data=d).fit()
    a2 = anova_lm(ols, typ=2)
    ss_res = a2.loc["Residual", "sum_sq"]
    mh = smf.ols(f, data=d).fit(cov_type="HAC", cov_kwds={"maxlags": lags or pc.nw_lags(len(d))})
    names = list(mh.params.index)
    terms = {"Mùa vụ": [n for n in names if n.startswith("C(season") and ":" not in n],
             "Chế độ biến động": [n for n in names if n.startswith("C(vol_regime") and ":" not in n],
             "Tương tác": [n for n in names if ":" in n]}
    keymap = {"Mùa vụ": a2.index[0], "Chế độ biến động": a2.index[1], "Tương tác": a2.index[2]}
    rows = []
    for t, nm in terms.items():
        w = mh.wald_test(", ".join(f"{x} = 0" for x in nm), scalar=True)
        row = a2.loc[keymap[t]]
        rows.append({"bai": "A3", "mau": tag, "mat_hang": pc.CROP_VI[crop], "Y": "|r|", "hang_muc": t, "N": len(d),
                     "F_co_dien_typeII": row.F, "df": int(row.df), "p_F_co_dien": row["PR(>F)"],
                     "partial_eta2": row.sum_sq / (row.sum_sq + ss_res),
                     "HAC_Wald": float(w.statistic), "HAC_df": len(nm), "p_HAC": float(w.pvalue)})
    cm = d.groupby(["season", "vol_regime"])["absr_pct"].agg(["count", "mean", "sem"]).reset_index()
    cm["mat_hang"] = pc.CROP_VI[crop]
    return rows, cm

two_rows, cell_rows, two_sens = [], [], []
for crop, df in W.items():
    rows, cm = two_way(df, crop)
    two_rows += rows
    cell_rows.append(cm)
    two_sens += two_way(df[~df.eval_exclude].reset_index(drop=True), crop, "weekly_loc_eval_exclude")[0]
    two_sens += two_way(D[crop], crop, "daily_HAC14", lags=14)[0]
two = pd.DataFrame(two_rows)
two_sens = pd.DataFrame(two_sens)
pc.save_table(two_sens, "05_a3_do_nhay")
cells = pd.concat(cell_rows)
pc.save_table(cells, "05_a3_trung_binh_o")
two.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
for ax, crop in zip(axes, ("coffee", "corn")):
    c = cells[cells.mat_hang == pc.CROP_VI[crop]]
    cats = [s for s in W[crop].season.cat.categories if s in set(c.season)]
    for k_, (vr, ls) in enumerate(zip(["Thấp", "Trung bình", "Cao"], [":", "--", "-"])):
        cc = c[c.vol_regime == vr].set_index("season").loc[cats]
        x = np.arange(len(cats)) + (k_ - 1) * 0.06
        ax.errorbar(x, cc["mean"], yerr=1.96 * cc["sem"], ls=ls, marker="o", capsize=3, color=COL[crop], alpha=0.5 + 0.25 * k_,
                    label=f"Biến động {vr.lower()}")
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([s.replace(" (", "\n(") for s in cats], fontsize=8)
    ax.set_ylabel("|r| tuần kế tiếp (%), trung bình ± 1,96·SE")
    ax.set_title(pc.CROP_VI[crop]); ax.legend(fontsize=7.5)
fig.suptitle("Hình 18. A3 — Biểu đồ tương tác: mùa vụ × chế độ biến động đối với |r| tuần kế tiếp", y=1.03)
fig.text(0, -0.08, "SE thông thường (chỉ để minh họa); kiểm định dựa trên HAC (bảng 05_anova_hai_nhan_to). 51 tuần đầu không xếp chế độ.\n"
         + pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H18_tuong_tac_a3")
plt.show()

# %% [markdown]
# ## 5. Hiệu chỉnh nhiều phép kiểm định trên toàn họ ANOVA (BH trên p_HAC)

# %%
fam = pd.concat([one.assign(hang_muc="Nhân tố chính")[["bai", "mat_hang", "Y", "hang_muc", "p_HAC"]],
                 two[["bai", "mat_hang", "Y", "hang_muc", "p_HAC"]]], ignore_index=True)
fam["q_BH"] = pc.bh_fdr(fam["p_HAC"])
fam["ket_luan_thong_ke"] = np.where(fam.q_BH < 0.05, "Bác bỏ H0 (q < 0,05)", "Không đủ bằng chứng bác bỏ H0")
one = one.merge(fam[fam.bai.isin(["A1", "A2"])][["bai", "mat_hang", "Y", "q_BH"]], on=["bai", "mat_hang", "Y"])
two = two.merge(fam[fam.bai == "A3"][["mat_hang", "hang_muc", "q_BH"]], on=["mat_hang", "hang_muc"])
pc.save_table(one, "05_anova_mot_nhan_to")
pc.save_table(two, "05_anova_hai_nhan_to")
pc.save_table(fam, "05_ho_kiem_dinh_bh")
fam.round(4)

# %% [markdown]
# ## 6. Phân tích độ nhạy
# (a) mẫu weekly đã lọc `eval_exclude`; (b) daily với HAC lag 14; (c) hai nửa thời gian; (d) ENSO với ngưỡng ±1,0;
# (e) ENSO với HAC lag dài (26, 52 tuần) và block bootstrap khối dài (26, 52 tuần) — vì pha ENSO kéo dài nhiều tháng.

# %%
sens = []
for crop in ("coffee", "corn"):
    dfw = W[crop]
    filt = dfw[~dfw.eval_exclude].reset_index(drop=True)
    half = len(dfw) // 2
    for g, label in [("season", "A1"), ("enso_phase", "A2")]:
        for y in ["r_pct", "absr_pct"]:
            sens.append(one_way(filt, y, g, crop, label, tag="weekly_loc_eval_exclude"))
            sens.append(one_way(D[crop], y, g, crop, label, lags=14, tag="daily_HAC14"))
            sens.append(one_way(dfw.iloc[:half].reset_index(drop=True), y, g, crop, label, tag=f"nua_dau_den_{dfw.Date.iloc[half-1].year}"))
            sens.append(one_way(dfw.iloc[half:].reset_index(drop=True), y, g, crop, label, tag="nua_sau"))
            if g == "enso_phase":
                sens.append(one_way(dfw, y, "enso_phase_1", crop, label, tag="ENSO_nguong_1.0"))
                for L in (26, 52):
                    sens.append(one_way(dfw, y, g, crop, label, lags=L, tag=f"ENSO_HAC_lag{L}"))
sens = pd.DataFrame(sens)
pc.save_table(sens, "05_do_nhay")
piv = pd.concat([one.assign(mau="chinh"), sens]).pivot_table(index=["bai", "mat_hang", "Y"], columns="mau", values="p_HAC")
pc.save_table(piv.reset_index(), "05_do_nhay_p_HAC")
piv.round(4)

# %%
boot_rows = []
for crop in ("coffee", "corn"):
    df = W[crop]
    for y in ["r_pct", "absr_pct"]:
        for blk in (10, 26, 52):
            bt = pc.boot_group_means(df[y], df["enso_phase"], block=blk, B=2000)
            bt["mat_hang"], bt["Y"], bt["block"] = pc.CROP_VI[crop], LAB[y], blk
            boot_rows.append(bt)
        bt = pc.boot_group_means(df[y], df["season"], block=10, B=2000)
        bt["mat_hang"], bt["Y"], bt["block"] = pc.CROP_VI[crop], LAB[y], 10
        bt["nhan_to"] = "season"
        boot_rows.append(bt)
boot = pd.concat(boot_rows)
boot["nhan_to"] = boot["nhan_to"].fillna("enso_phase")
boot["CI_loai_tru_0"] = (boot.diff_lo > 0) | (boot.diff_hi < 0)
pc.save_table(boot, "05_bootstrap_chenh_lech_nhom")
boot[boot.nhom != boot.ref].round(3)

# %% [markdown]
# ### Phân tích theo từng đợt ENSO
# Các tuần trong cùng một đợt La Niña/El Niño không độc lập: thông tin thực chất nằm ở **số đợt**, không phải số tuần. Mỗi đợt
# (chuỗi tuần liên tiếp cùng pha, ≥ 8 tuần) được tóm thành một giá trị: trung bình r của các tuần trong đợt. Nếu một vài đợt chi phối
# kết quả, phân tích này sẽ cho thấy.

# %%
from scipy.stats import binomtest, mannwhitneyu
ep_rows = []
for crop, df in W.items():
    run = (df.enso_phase != df.enso_phase.shift()).cumsum()
    for rid, g in df.groupby(run):
        if len(g) >= 8:
            ep_rows.append({"mat_hang": pc.CROP_VI[crop], "pha": str(g.enso_phase.iloc[0]), "bat_dau": str(g.Date.iloc[0].date()),
                            "ket_thuc": str(g.Date.iloc[-1].date()), "so_tuan": len(g), "mean_r": g.r_pct.mean(),
                            "mean_|r|": g.absr_pct.mean()})
ep = pd.DataFrame(ep_rows)
pc.save_table(ep, "05_enso_theo_dot")
ep_test = []
for m, g in ep.groupby("mat_hang"):
    ln, en = g[g.pha == "La Niña"].mean_r, g[g.pha == "El Niño"].mean_r
    ep_test.append({"mat_hang": m, "so_dot_LaNina": len(ln), "so_dot_ElNino": len(en),
                    "so_dot_LaNina_r_duong": int((ln > 0).sum()), "so_dot_ElNino_r_am": int((en < 0).sum()),
                    "trung_vi_r_LaNina": ln.median(), "trung_vi_r_ElNino": en.median(),
                    "MannWhitney_p_LaNina_vs_ElNino": mannwhitneyu(ln, en, alternative="two-sided").pvalue,
                    "trung_binh_r_LaNina_bo_dot_lon_nhat": ln.drop(ln.idxmax()).mean()})
ep_test = pd.DataFrame(ep_test)
pc.save_table(ep_test, "05_enso_theo_dot_kiem_dinh")
display(ep[ep.mat_hang == "Ngô"].round(3)) if "display" in dir() else print(ep[ep.mat_hang == "Ngô"].round(3))
ep_test.round(4)

# %% [markdown]
# ## 7. Kết luận theo từng bài (điền tự động từ kết quả)

# %%
def verdict(row):
    q = row.q_BH
    return ("Bác bỏ H0" if q < 0.05 else "Không bác bỏ H0") + f" (p_HAC = {row.p_HAC:.3g}, q_BH = {q:.3g})"

concl = []
for _, r in one.iterrows():
    concl.append({"Bai": r.bai, "Nhan_to": r.nhan_to, "Bien_phu_thuoc": f"{r.Y} tuần kế tiếp", "Mat_hang": r.mat_hang, "N": r.N,
                  "Phuong_phap_chinh": f"OLS biến giả + HAC (lag {r.HAC_lags}), Wald χ²({r.HAC_df})",
                  "Thong_ke": round(r.HAC_Wald, 3), "df": r.HAC_df, "p": r.p_HAC, "q_BH": r.q_BH,
                  "Hieu_ung": f"ω² = {r.omega2:.4f}; ε²(KW) = {r.epsilon2_KW:.4f}",
                  "Tham_chieu": f"F = {r.F_co_dien:.2f} (p {r.p_F_co_dien:.3g}); Welch F = {r.Welch_F:.2f} (p {r.p_Welch:.3g}); KW H = {r.KW_H:.2f} (p {r.p_KW:.3g})",
                  "Gia_dinh": ("Phương sai không đồng nhất" if r.BrownForsythe_p < 0.05 else "Phương sai đồng nhất")
                              + f"; ACF1 |phần dư| = {r['ACF1_|phan_du|']:.2f}; kurtosis phần dư = {r.kurt_phan_du:.2f}",
                  "Ket_luan": verdict(r)})
for _, r in two.iterrows():
    concl.append({"Bai": "A3", "Nhan_to": r.hang_muc, "Bien_phu_thuoc": "|r| tuần kế tiếp", "Mat_hang": r.mat_hang, "N": r.N,
                  "Phuong_phap_chinh": f"Two-way OLS + HAC, Wald χ²({r.HAC_df})", "Thong_ke": round(r.HAC_Wald, 3), "df": r.HAC_df,
                  "p": r.p_HAC, "q_BH": r.q_BH, "Hieu_ung": f"partial η² = {r.partial_eta2:.4f}",
                  "Tham_chieu": f"F type II = {r.F_co_dien_typeII:.2f} (p {r.p_F_co_dien:.3g})", "Gia_dinh": "Như A1",
                  "Ket_luan": verdict(r)})
concl = pd.DataFrame(concl)
pc.save_table(concl, "05_bang_ket_qua_anova", decimals=None)
concl

# %% [markdown]
# **Diễn giải đúng mức.** "Không bác bỏ H0" nghĩa là dữ liệu không đủ bằng chứng về khác biệt ở mức α sau hiệu chỉnh — **không**
# chứng minh các nhóm bằng nhau. "Bác bỏ H0" là khác biệt thống kê trong mẫu quan sát, **không** chứng minh mùa vụ/ENSO gây ra khác
# biệt (có thể đồng biến với yếu tố khác như mùa báo cáo USDA, đáo hạn hợp đồng). Mức thực tiễn được đánh giá qua ω²/ε²/partial η²
# và độ lớn chênh lệch (điểm %).

# %%
findings = []
for _, r in concl.iterrows():
    if r.Bai != "A3":
        rr = one[(one.bai == r.Bai) & (one.mat_hang == r.Mat_hang) & (one.Y + " tuần kế tiếp" == r.Bien_phu_thuoc)]
        p = piv.loc[(r.Bai, r.Mat_hang, r.Bien_phu_thuoc.split(" ")[0])].drop(labels=["chinh"], errors="ignore").dropna()
        means = rr.mean_nhom.iloc[0]
    else:
        p = two_sens[(two_sens.mat_hang == r.Mat_hang) & (two_sens.hang_muc == r.Nhan_to)].set_index("mau").p_HAC
        means = "xem 05_a3_trung_binh_o.csv"
    n_sig, n_all = int((p < 0.05).sum()), len(p)
    sens_txt = f" Độ nhạy: {n_sig}/{n_all} mẫu phụ có p_HAC < 0,05 ({', '.join(f'{k}: {v:.3g}' for k, v in p.items())})."
    if r.q_BH < 0.05:
        conf = "Cao" if n_sig >= max(2, int(np.ceil(0.75 * n_all))) else "Trung bình"
    else:
        conf = "Cao (đối với kết luận không có bằng chứng)" if (r.p > 0.2 and n_sig == 0) else "Thấp–trung bình (bằng chứng yếu/không ổn định)"
    findings.append(dict(ID="", cau_hoi={"A1": "CH2a", "A2": "CH2c", "A3": "CH2b"}[r.Bai],
                         bien_nhom=f"{r.Bai}: {r.Bien_phu_thuoc} ~ {r.Nhan_to} ({r.Mat_hang})",
                         phat_hien=f"{r.Ket_luan}; {r.Hieu_ung}; trung bình nhóm: {means}." + sens_txt,
                         bang_chung="tables/05_bang_ket_qua_anova.csv; 05_do_nhay_p_HAC.csv; 05_a3_do_nhay.csv; 05_hau_kiem.csv",
                         ho_tro_thong_ke=r.Phuong_phap_chinh + f"; BH trên {len(fam)} kiểm định", loai="Đã kiểm định",
                         do_tin_cay=conf, han_che="Dữ liệu quan sát; nhóm không ngẫu nhiên; HAC dựa trên tiệm cận", buoc_tiep="—",
                         du_lieu="weekly", n=str(r.N)))
et = ep_test.set_index("mat_hang")
findings.append(dict(ID="", cau_hoi="CH2c", bien_nhom="ENSO theo từng đợt (ngô, r)",
                     phat_hien=f"{et.loc['Ngô','so_dot_LaNina_r_duong']}/{et.loc['Ngô','so_dot_LaNina']} đợt La Niña có r trung bình dương; "
                               f"{et.loc['Ngô','so_dot_ElNino_r_am']}/{et.loc['Ngô','so_dot_ElNino']} đợt El Niño có r trung bình âm; "
                               f"Mann–Whitney giữa các đợt p = {et.loc['Ngô','MannWhitney_p_LaNina_vs_ElNino']:.3g}; "
                               f"bỏ đợt La Niña có r cao nhất, trung bình r các đợt La Niña còn lại = {et.loc['Ngô','trung_binh_r_LaNina_bo_dot_lon_nhat']:.3f}%",
                     bang_chung="tables/05_enso_theo_dot.csv; 05_enso_theo_dot_kiem_dinh.csv", ho_tro_thong_ke="Đơn vị phân tích = đợt ENSO (≥ 8 tuần)",
                     loai="Phân tích độ nhạy (đơn vị = đợt)", do_tin_cay="Trung bình (ít đợt, n = 17)", han_che="Số đợt rất nhỏ; ngưỡng 8 tuần là quy ước",
                     buoc_tiep="Cần thêm dữ liệu dài hơn (trước 2004) để xác nhận", du_lieu="corn_weekly", n=f"{int(et.loc['Ngô','so_dot_LaNina'] + et.loc['Ngô','so_dot_ElNino'])} đợt"))
fd = pd.DataFrame(findings)
fd["ID"] = [f"F{24 + i}" for i in range(len(fd))]
fd.to_csv(pc.OUT / "findings_05.csv", index=False)
fd[["ID", "bien_nhom", "phat_hien"]]
