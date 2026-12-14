# %% [markdown]
# # 04 — Phân tích nhiều biến (Multivariate Analysis)
#
# **Câu hỏi (CH5, phần đa biến):** Khi đưa đồng thời các nhóm biến thị trường, thời tiết, vĩ mô, vị thế, khí hậu, liên thị trường
# và mùa vụ vào cùng một mô hình, liên hệ nào còn lại? Kết quả đa biến có thay đổi nhận định của phân tích hai biến không?
#
# **Thiết kế:**
# * Y: r (lợi suất tuần kế tiếp) và |r| (độ lớn biến động tuần kế tiếp), weekly, từng mặt hàng.
# * X: 19 biến chọn lọc của NB03 (đều có tại t, dạng dừng) + biến giả mùa vụ (kiểm soát chu kỳ năm).
#   Không đưa mức giá, target hay `eval_exclude` vào X. Chuẩn hóa z-score bằng trung bình/độ lệch chuẩn của **70% đầu mẫu**
#   (giai đoạn train của repo) để bước đánh giá ngoài mẫu không dùng thông tin tương lai.
# * Ước lượng: OLS với **sai số chuẩn HAC Newey–West**; kiểm định Wald (HAC) theo từng nhóm biến; R² tăng thêm khi bỏ nhóm;
#   R² **ngoài mẫu** (ước lượng trên 70% đầu, đánh giá trên 30% sau) để tách "giải thích trong mẫu" khỏi "khả năng dự báo".
# * Chẩn đoán: VIF, tự tương quan phần dư (Ljung–Box), phương sai thay đổi (Breusch–Pagan), phân phối phần dư, ổn định hệ số
#   theo 3 thời kỳ. Tương tác: volatility_20d × mùa vụ (với |r|).
# * PCA chỉ dùng cho **khối thời tiết** (nhiều biến trùng thông tin) để mô tả cấu trúc và làm kiểm tra độ bền.

# %%
import sys
from pathlib import Path
here = Path.cwd().resolve()
sys.path.insert(0, str(next(p for p in [here, *here.parents, here / "phan-tich-du-lieu" / "thong_ke"]
                            if (p / "pda_common.py").exists())))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from scipy.stats import jarque_bera
import pda_common as pc

COL = pc.set_style()
pd.set_option("display.width", 220, "display.max_columns", 30)
data = pc.load_all()
W = {c: data[f"{c}_weekly"].copy() for c in ("coffee", "corn")}
findings = []
biv = pd.read_csv(pc.TAB / "03_hai_bien_weekly.csv")

# %%
def prepare(df):
    xs = pc.selected_x(df)
    allx = [x for g in xs.values() for x in g]
    cut = int(len(df) * pc.SPLIT_TRAIN)
    mu, sd = df[allx].iloc[:cut].mean(), df[allx].iloc[:cut].std()
    Z = (df[allx] - mu) / sd
    season = pc.season_group(df)
    S = pd.get_dummies(season, prefix="season", drop_first=True, dtype=float)
    S.columns = [c.split("_", 1)[1] for c in S.columns]
    return xs, allx, Z, S, season, cut

# %% [markdown]
# ## 1. Ma trận tương quan và đa cộng tuyến

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
vif_rows = []
for ax, (crop, df) in zip(axes, W.items()):
    xs, allx, Z, S, season, cut = prepare(df)
    cm = pd.concat([df[allx], df[["r_pct", "absr_pct"]]], axis=1).corr("spearman")
    im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
    labs = allx + ["r", "|r|"]
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=7)
    for i in range(len(labs)):
        for j in range(len(labs)):
            if i != j and abs(cm.values[i, j]) >= 0.4:
                ax.text(j, i, f"{cm.values[i, j]:.1f}", ha="center", va="center", fontsize=5.5)
    ax.set_title(f"{pc.CROP_VI[crop]} (n={len(df)})")
    ax.grid(False)
    Xv = sm.add_constant(pd.concat([Z, S], axis=1))
    for i, c in enumerate(Xv.columns):
        if c == "const":
            continue
        vif_rows.append({"mat_hang": pc.CROP_VI[crop], "bien": c, "VIF": variance_inflation_factor(Xv.values, i)})
fig.colorbar(im, ax=axes, shrink=0.6, label="Spearman ρ")
fig.suptitle("Hình 14. Ma trận tương quan Spearman giữa các biến giải thích và r, |r| (weekly)", y=0.98)
fig.text(0.02, 0.01, "Chỉ ghi số khi |ρ| ≥ 0,4. " + pc.SOURCE_NOTE, fontsize=8)
pc.save_fig(fig, "H14_ma_tran_tuong_quan")
plt.show()
vif = pd.DataFrame(vif_rows)
pc.save_table(vif, "04_vif")
vif.pivot(index="bien", columns="mat_hang", values="VIF").round(2).sort_values("Cà phê", ascending=False)

# %% [markdown]
# Ngưỡng thường dùng: VIF > 5 là đáng lo, > 10 là nghiêm trọng. Bảng trên cho biết có cần bỏ biến trước khi diễn giải hệ số không.

# %% [markdown]
# ## 2. Mô hình đa biến với HAC: r và |r|

# %%
def fit_hac(y, X, lags):
    return sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

def wald_block(m, names):
    names = [n for n in names if n in m.params.index]
    R = np.zeros((len(names), len(m.params)))
    for i, n in enumerate(names):
        R[i, list(m.params.index).index(n)] = 1
    w = m.wald_test(R, scalar=True)
    return float(w.statistic), float(w.pvalue), len(names)

coef_rows, block_rows, diag_rows, oos_rows = [], [], [], []
models = {}
for crop, df in W.items():
    xs, allx, Z, S, season, cut = prepare(df)
    X = pd.concat([Z, S], axis=1)
    lags = pc.nw_lags(len(df))
    blocks = {**xs, "Mùa vụ": list(S.columns)}
    for y in ["r_pct", "absr_pct"]:
        m = fit_hac(df[y], X, lags)
        models[(crop, y)] = m
        ci = m.conf_int()
        for v in X.columns:
            coef_rows.append({"mat_hang": pc.CROP_VI[crop], "Y": y, "bien": v, "nhom": next(g for g, c in blocks.items() if v in c),
                              "he_so": m.params[v], "CI95_lo": ci.loc[v, 0], "CI95_hi": ci.loc[v, 1],
                              "t_HAC": m.tvalues[v], "p_HAC": m.pvalues[v]})
        for g, names in blocks.items():
            stat, p, k = wald_block(m, names)
            m_wo = sm.OLS(df[y], sm.add_constant(X.drop(columns=names))).fit()
            block_rows.append({"mat_hang": pc.CROP_VI[crop], "Y": y, "nhom": g, "so_bien": k, "Wald_HAC": stat, "p_Wald_HAC": p,
                               "R2_tang_them": m.rsquared - m_wo.rsquared})
        resid = m.resid
        lb = acorr_ljungbox(resid, lags=[4, 8], return_df=True)
        bp = het_breuschpagan(resid, sm.add_constant(X))
        diag_rows.append({"mat_hang": pc.CROP_VI[crop], "Y": y, "n": int(m.nobs), "k": int(m.df_model),
                          "R2": m.rsquared, "R2_adj": m.rsquared_adj, "F_HAC_p": float(m.f_pvalue),
                          "LjungBox_p_lag4": lb.lb_pvalue.iloc[0], "LjungBox_p_lag8": lb.lb_pvalue.iloc[1],
                          "BreuschPagan_p": bp[1], "JB_p_phan_du": jarque_bera(resid).pvalue,
                          "skew_phan_du": resid.skew(), "kurt_phan_du": resid.kurt(), "HAC_lags": lags})
        # Ngoài mẫu: ước lượng trên 70% đầu, đánh giá trên 30% sau so với trung bình train
        mt = sm.OLS(df[y].iloc[:cut], sm.add_constant(X.iloc[:cut])).fit()
        pred = mt.predict(sm.add_constant(X.iloc[cut:], has_constant="add"))
        yt = df[y].iloc[cut:]
        bench = df[y].iloc[:cut].mean()
        oos_rows.append({"mat_hang": pc.CROP_VI[crop], "Y": y, "n_train": cut, "n_test": len(yt),
                         "test_tu": str(df.Date.iloc[cut].date()), "R2_trong_mau_train": mt.rsquared,
                         "R2_ngoai_mau": 1 - ((yt - pred) ** 2).sum() / ((yt - bench) ** 2).sum(),
                         "tuong_quan_du_bao_thuc_te": np.corrcoef(pred, yt)[0, 1]})
coefs, blocks_t, diag, oos = map(pd.DataFrame, (coef_rows, block_rows, diag_rows, oos_rows))
coefs["p_HAC_BH"] = coefs.groupby(["mat_hang", "Y"])["p_HAC"].transform(pc.bh_fdr)
for t, nm in [(coefs, "04_he_so_da_bien"), (blocks_t, "04_kiem_dinh_theo_nhom_bien"),
              (diag, "04_chan_doan_mo_hinh"), (oos, "04_ngoai_mau")]:
    pc.save_table(t, nm)
diag.round(4)

# %%
oos.round(4)

# %% [markdown]
# R² ngoài mẫu âm nghĩa là dự báo bằng mô hình **kém hơn** dùng trung bình của giai đoạn train — tức liên hệ trong mẫu
# không chuyển thành khả năng dự báo ở giai đoạn sau.

# %%
blocks_t.pivot_table(index="nhom", columns=["mat_hang", "Y"], values=["p_Wald_HAC", "R2_tang_them"]).round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
order = list(coefs[coefs.mat_hang == "Ngô"].query("Y=='r_pct'").bien)
order = [o for o in dict.fromkeys(list(coefs[coefs.mat_hang == "Cà phê"].query("Y=='r_pct'").bien) + order)]
for ax, y, ttl in zip(axes, ["r_pct", "absr_pct"], ["Y = r tuần kế tiếp (%)", "Y = |r| tuần kế tiếp (%)"]):
    for k, crop in enumerate(("coffee", "corn")):
        t = coefs[(coefs.mat_hang == pc.CROP_VI[crop]) & (coefs.Y == y)].set_index("bien")
        xs_ = [o for o in order if o in t.index]
        yp = np.array([order.index(o) for o in xs_]) + (k - 0.5) * 0.3
        tt = t.loc[xs_]
        sig = (tt.p_HAC_BH < 0.05).values
        ax.errorbar(tt.he_so, yp, xerr=[tt.he_so - tt.CI95_lo, tt.CI95_hi - tt.he_so], fmt="none", ecolor=COL[crop], alpha=0.6)
        ax.scatter(tt.he_so[~sig], yp[~sig], facecolors="white", edgecolors=COL[crop], s=20, zorder=3)
        ax.scatter(tt.he_so[sig], yp[sig], color=COL[crop], s=24, zorder=3, label=f"{pc.CROP_VI[crop]} (tô đặc: q_BH < 0,05)")
    ax.axvline(0, color="grey", lw=0.8)
    ax.tick_params(axis="x", labelrotation=45)
    ax.set_title(ttl); ax.set_xlabel("Hệ số (điểm % trên 1 độ lệch chuẩn của X;\nbiến giả mùa vụ: so với Ngoài vụ)")
axes[0].set_yticks(range(len(order)))
axes[0].set_yticklabels([pc.X_LABEL.get(o, o) for o in order], fontsize=7.5)
axes[0].invert_yaxis()
axes[1].legend(fontsize=8, loc="lower right")
fig.suptitle("Hình 15. Hệ số hồi quy đa biến (OLS, CI95 HAC Newey–West), weekly 2004–2026", y=1.0)
fig.text(0, -0.03, "Mỗi mô hình gồm toàn bộ 19 biến chuẩn hóa + biến giả mùa vụ. q_BH hiệu chỉnh trong từng mô hình. "
         + pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H15_he_so_da_bien")
plt.show()

# %% [markdown]
# ## 3. Hai biến so với đa biến: nhận định có thay đổi không?

# %%
cmp_rows = []
for crop in ("coffee", "corn"):
    for y in ["r_pct", "absr_pct"]:
        b = biv[(biv.dataset == f"{crop}_weekly") & (biv.Y == y)].set_index("X")
        c = coefs[(coefs.mat_hang == pc.CROP_VI[crop]) & (coefs.Y == y)].set_index("bien")
        for x in b.index:
            bsig, msig = b.loc[x, "p_HAC_BH"] < 0.05, c.loc[x, "p_HAC_BH"] < 0.05
            cmp_rows.append({"mat_hang": pc.CROP_VI[crop], "Y": y, "X": x, "rho_hai_bien": b.loc[x, "spearman_rho"],
                             "q_hai_bien": b.loc[x, "p_HAC_BH"], "he_so_da_bien": c.loc[x, "he_so"], "q_da_bien": c.loc[x, "p_HAC_BH"],
                             "thay_doi": ("Giữ ý nghĩa, cùng dấu" if bsig and msig and np.sign(b.loc[x, "spearman_rho"]) == np.sign(c.loc[x, "he_so"])
                                          else "Mất ý nghĩa khi kiểm soát" if bsig and not msig
                                          else "Chỉ có ý nghĩa khi kiểm soát" if msig and not bsig
                                          else "Đổi dấu" if bsig and msig else "Không ý nghĩa ở cả hai")})
cmp_ = pd.DataFrame(cmp_rows)
pc.save_table(cmp_, "04_so_sanh_hai_bien_da_bien")
cmp_[cmp_.thay_doi != "Không ý nghĩa ở cả hai"].round(4)

# %% [markdown]
# ### 3b. Kiểm tra nhiễu do chu kỳ năm: thay biến giả mùa vụ bằng 11 biến giả tháng
# Một số biến thời tiết (ví dụ số ngày lạnh, số ngày nóng) có chu kỳ năm rất mạnh; nếu biến động thị trường cũng có chu kỳ năm thì
# liên hệ có thể chỉ phản ánh mùa. Biến giả tháng kiểm soát chu kỳ năm chặt hơn 3–4 nhóm mùa vụ.

# %%
mfe_rows = []
for crop, df in W.items():
    xs, allx, Z, S, season, cut = prepare(df)
    M = pd.get_dummies(df["month"], prefix="thang", drop_first=True, dtype=float)
    for y in ["r_pct", "absr_pct"]:
        m = fit_hac(df[y], pd.concat([Z, M], axis=1), pc.nw_lags(len(df)))
        q = pc.bh_fdr(m.pvalues[allx])
        base = coefs[(coefs.mat_hang == pc.CROP_VI[crop]) & (coefs.Y == y)].set_index("bien")
        for v in allx:
            mfe_rows.append({"mat_hang": pc.CROP_VI[crop], "Y": y, "bien": v, "he_so_FE_thang": m.params[v],
                             "q_BH_FE_thang": q[v], "he_so_bien_gia_mua_vu": base.loc[v, "he_so"],
                             "q_BH_bien_gia_mua_vu": base.loc[v, "p_HAC_BH"]})
mfe = pd.DataFrame(mfe_rows)
mfe["ket_luan"] = np.where((mfe.q_BH_bien_gia_mua_vu < 0.05) & (mfe.q_BH_FE_thang < 0.05), "Bền với FE tháng",
                   np.where(mfe.q_BH_bien_gia_mua_vu < 0.05, "Mất khi dùng FE tháng",
                            np.where(mfe.q_BH_FE_thang < 0.05, "Chỉ có ý nghĩa với FE tháng", "Không ý nghĩa")))
pc.save_table(mfe, "04_kiem_tra_fe_thang")
mfe[mfe.ket_luan != "Không ý nghĩa"].round(4)

# %% [markdown]
# ## 4. Tương tác: tính tụ cụm biến động có khác nhau giữa các mùa vụ không? (|r| ~ volatility_20d × mùa vụ)

# %%
int_rows = []
for crop, df in W.items():
    xs, allx, Z, S, season, cut = prepare(df)
    inter = S.mul(Z["volatility_20d"], axis=0)
    inter.columns = [f"vol20×{c}" for c in S.columns]
    X = pd.concat([Z, S, inter], axis=1)
    m = fit_hac(df["absr_pct"], X, pc.nw_lags(len(df)))
    stat, p, k = wald_block(m, list(inter.columns))
    for c in inter.columns:
        int_rows.append({"mat_hang": pc.CROP_VI[crop], "bien": c, "he_so": m.params[c], "p_HAC": m.pvalues[c],
                         "Wald_tuong_tac_chung": stat, "p_Wald_chung": p, "so_bac_tu_do": k})
inter_t = pd.DataFrame(int_rows)
pc.save_table(inter_t, "04_tuong_tac_vol_mua_vu")
inter_t.round(4)

# %% [markdown]
# ## 5. Ổn định hệ số theo thời kỳ (structural stability)

# %%
stab_rows = []
key_vars = ["volatility_20d", "px_z_1y", "ret_2w", "enso_oni", "vix_z_1y", "usd_z_1y"]
for crop, df in W.items():
    xs, allx, Z, S, season, cut = prepare(df)
    X = pd.concat([Z, S], axis=1)
    per = pc.period_group(df)
    for p_ in per.cat.categories:
        mk = (per == p_).values
        for y in ["r_pct", "absr_pct"]:
            m = fit_hac(df[y][mk], X[mk], pc.nw_lags(mk.sum()))
            for v in key_vars:
                if v in m.params:
                    stab_rows.append({"mat_hang": pc.CROP_VI[crop], "Y": y, "thoi_ky": p_, "n": int(mk.sum()), "bien": v,
                                      "he_so": m.params[v], "p_HAC": m.pvalues[v]})
stab = pd.DataFrame(stab_rows)
pc.save_table(stab, "04_on_dinh_he_so_theo_thoi_ky")
stab.pivot_table(index=["mat_hang", "Y", "bien"], columns="thoi_ky", values="he_so").round(3)

# %% [markdown]
# ## 6. PCA khối thời tiết — cấu trúc và mức trùng thông tin
# Mục đích duy nhất: mô tả mức trùng lặp của ~23 biến thời tiết weekly và kiểm tra xem thay 5 biến thời tiết chọn lọc bằng
# vài thành phần chính có làm thay đổi kết luận không. Chuẩn hóa bằng thống kê của 70% đầu mẫu. PCA **không** là bằng chứng nhân quả.

# %%
from sklearn.decomposition import PCA
pca_rows, load_rows, pca_test = [], [], []
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for k_, (crop, df) in enumerate(W.items()):
    feats = pc.feature_policy.feature_columns(pd.read_csv(pc.paths.PROCESSED / f"integrated_{crop}_weekly.csv", nrows=5))
    wcols = [c for c in feats if pc.variable_group(c) == "Thời tiết" and df[c].std() > 0]
    cut = int(len(df) * pc.SPLIT_TRAIN)
    mu, sd = df[wcols].iloc[:cut].mean(), df[wcols].iloc[:cut].std()
    Zw = ((df[wcols] - mu) / sd).values
    p = PCA(random_state=pc.SEED).fit(Zw[:cut])
    ev = p.explained_variance_ratio_
    axes[0].plot(range(1, len(ev) + 1), np.cumsum(ev), marker="o", ms=3, color=COL[crop], label=f"{pc.CROP_VI[crop]} ({len(wcols)} biến)")
    pca_rows += [{"mat_hang": pc.CROP_VI[crop], "PC": i + 1, "ty_le_phuong_sai": e, "tich_luy": c}
                 for i, (e, c) in enumerate(zip(ev, np.cumsum(ev)))]
    L = pd.DataFrame(p.components_[:3].T, index=wcols, columns=["PC1", "PC2", "PC3"])
    for pcn in L.columns:
        for v, val in L[pcn].items():
            load_rows.append({"mat_hang": pc.CROP_VI[crop], "PC": pcn, "bien": v, "loading": val})
    top = L["PC1"].abs().sort_values(ascending=False).head(8).index
    axes[k_ + 1].barh(range(len(top)), L.loc[top, "PC1"], color=COL[crop], alpha=0.8, label="PC1")
    axes[k_ + 1].barh(np.arange(len(top)) + 0.35, L.loc[top, "PC2"], height=0.35, color=COL["neutral"], label="PC2")
    axes[k_ + 1].set_yticks(range(len(top))); axes[k_ + 1].set_yticklabels(top, fontsize=7)
    axes[k_ + 1].invert_yaxis(); axes[k_ + 1].set_title(f"{pc.CROP_VI[crop]}: loading lớn nhất của PC1")
    axes[k_ + 1].legend(fontsize=7); axes[k_ + 1].set_xlabel("Loading")
    # Kiểm tra độ bền: thay 5 biến thời tiết bằng 3 PC đầu
    PCs = pd.DataFrame(p.transform(Zw)[:, :3], columns=["wPC1", "wPC2", "wPC3"], index=df.index)
    xs, allx, Z, S, season, cut2 = prepare(df)
    Z2 = Z.drop(columns=xs["Thời tiết"])
    for y in ["r_pct", "absr_pct"]:
        m = fit_hac(df[y], pd.concat([Z2, PCs, S], axis=1), pc.nw_lags(len(df)))
        stat, pv, kk = wald_block(m, list(PCs.columns))
        pca_test.append({"mat_hang": pc.CROP_VI[crop], "Y": y, "Wald_HAC_3PC_thoi_tiet": stat, "p": pv,
                         "p_khoi_thoi_tiet_5_bien_goc": blocks_t[(blocks_t.mat_hang == pc.CROP_VI[crop]) & (blocks_t.Y == y)
                                                                 & (blocks_t.nhom == "Thời tiết")].p_Wald_HAC.iloc[0]})
axes[0].set_xlabel("Số thành phần"); axes[0].set_ylabel("Tỷ lệ phương sai tích lũy"); axes[0].axhline(0.8, ls=":", color="grey")
axes[0].set_title("Phương sai giải thích tích lũy"); axes[0].legend(fontsize=7.5)
fig.suptitle("Hình 16. PCA khối biến thời tiết (fit trên 70% đầu mẫu, weekly)", y=1.04)
fig.text(0, -0.06, pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H16_pca_thoi_tiet")
plt.show()
pca_var, pca_load, pca_test = map(pd.DataFrame, (pca_rows, load_rows, pca_test))
pc.save_table(pca_var, "04_pca_phuong_sai"); pc.save_table(pca_load, "04_pca_loading"); pc.save_table(pca_test, "04_pca_kiem_tra_do_ben")
print(pca_var.groupby("mat_hang").apply(lambda t: int((t.tich_luy < 0.8).sum() + 1)).rename("so_PC_dat_80%"))
pca_test.round(4)

# %% [markdown]
# ## 7. Ghi nhận phát hiện

# %%
def blk(crop, y, g):
    r = blocks_t[(blocks_t.mat_hang == pc.CROP_VI[crop]) & (blocks_t.Y == y) & (blocks_t.nhom == g)].iloc[0]
    return r

def diag_r(crop, y):
    return diag[(diag.mat_hang == pc.CROP_VI[crop]) & (diag.Y == y)].iloc[0]

def oos_r(crop, y):
    return oos[(oos.mat_hang == pc.CROP_VI[crop]) & (oos.Y == y)].iloc[0]

sig_blocks_r = blocks_t[(blocks_t.Y == "r_pct") & (blocks_t.p_Wald_HAC < 0.05)]
sig_blocks_a = blocks_t[(blocks_t.Y == "absr_pct") & (blocks_t.p_Wald_HAC < 0.05)]
lost = cmp_[cmp_.thay_doi == "Mất ý nghĩa khi kiểm soát"]
kept = cmp_[cmp_.thay_doi == "Giữ ý nghĩa, cùng dấu"]
vif_max = vif.groupby("mat_hang").VIF.max()
n80 = pca_var.groupby("mat_hang").apply(lambda t: int((t.tich_luy < 0.8).sum() + 1))
findings += [
    dict(ID="F18", cau_hoi="CH5", bien_nhom="Đa cộng tuyến",
         phat_hien="VIF lớn nhất: " + "; ".join(f"{k} {v:.2f}" for k, v in vif_max.items()) +
                   " — " + ("không vượt 5, giữ toàn bộ biến" if vif_max.max() < 5 else "có biến VIF > 5, xem bảng 04_vif"),
         bang_chung="tables/04_vif.csv", ho_tro_thong_ke="VIF", loai="Chẩn đoán", do_tin_cay="Cao",
         han_che="VIF chỉ đo đa cộng tuyến tuyến tính", buoc_tiep="—", du_lieu="weekly", n="1167"),
    dict(ID="F19", cau_hoi="CH5", bien_nhom="Mô hình đa biến của r",
         phat_hien=(f"R² trong mẫu: cà phê {diag_r('coffee','r_pct').R2:.3f}, ngô {diag_r('corn','r_pct').R2:.3f}; "
                    f"R² ngoài mẫu (30% cuối): cà phê {oos_r('coffee','r_pct').R2_ngoai_mau:.3f}, ngô {oos_r('corn','r_pct').R2_ngoai_mau:.3f}. "
                    "Nhóm biến có Wald HAC p < 0,05: " + ("; ".join(f"{x.mat_hang} {x.nhom} (p={x.p_Wald_HAC:.3g}, ΔR²={x.R2_tang_them:.3f})"
                                                                   for _, x in sig_blocks_r.iterrows()) or "không có")),
         bang_chung="tables/04_chan_doan_mo_hinh.csv; 04_ngoai_mau.csv; 04_kiem_dinh_theo_nhom_bien.csv; H15",
         ho_tro_thong_ke="OLS HAC, Wald theo nhóm, R² ngoài mẫu", loai="Đã kiểm định", do_tin_cay="Cao",
         han_che="Mô hình tuyến tính; 7 nhóm Wald chưa hiệu chỉnh nhiều phép thử", buoc_tiep="—", du_lieu="weekly", n="1167"),
    dict(ID="F20", cau_hoi="CH5", bien_nhom="Mô hình đa biến của |r|",
         phat_hien=(f"R² trong mẫu: cà phê {diag_r('coffee','absr_pct').R2:.3f}, ngô {diag_r('corn','absr_pct').R2:.3f}; "
                    f"R² ngoài mẫu: cà phê {oos_r('coffee','absr_pct').R2_ngoai_mau:.3f}, ngô {oos_r('corn','absr_pct').R2_ngoai_mau:.3f}. "
                    "Nhóm có Wald HAC p < 0,05: " + "; ".join(f"{x.mat_hang} {x.nhom} (p={x.p_Wald_HAC:.3g}, ΔR²={x.R2_tang_them:.3f})"
                                                              for _, x in sig_blocks_a.iterrows())),
         bang_chung="tables/04_kiem_dinh_theo_nhom_bien.csv; 04_ngoai_mau.csv; H15", ho_tro_thong_ke="OLS HAC, Wald",
         loai="Đã kiểm định", do_tin_cay="Cao", han_che="|r| lệch phải → phần dư không chuẩn (đã dùng HAC)", buoc_tiep="ANOVA A3",
         du_lieu="weekly", n="1167"),
    dict(ID="F21", cau_hoi="CH5", bien_nhom="Hai biến → đa biến",
         phat_hien=("Mất ý nghĩa khi kiểm soát các nhóm khác + mùa vụ: " + ("; ".join(f"{x.mat_hang} {x.X}→{x.Y}" for _, x in lost.iterrows()) or "không có")
                    + ". Giữ ý nghĩa và cùng dấu: " + ("; ".join(f"{x.mat_hang} {x.X}→{x.Y}" for _, x in kept.iterrows()) or "không có")),
         bang_chung="tables/04_so_sanh_hai_bien_da_bien.csv", ho_tro_thong_ke="So sánh q_BH hai biến (NB03) và đa biến",
         loai="Đã kiểm định", do_tin_cay="Trung bình–cao",
         han_che="Hai cách đo khác nhau (Spearman vs hệ số OLS chuẩn hóa)", buoc_tiep="Diễn giải trong báo cáo", du_lieu="weekly", n="1167"),
    dict(ID="F21b", cau_hoi="CH5", bien_nhom="Độ bền với biến giả tháng",
         phat_hien="Bền với FE tháng: " + ("; ".join(f"{x.mat_hang} {x.bien}→{x.Y} (hệ số {x.he_so_FE_thang:+.2f}, q={x.q_BH_FE_thang:.3g})"
                                                    for _, x in mfe[mfe.ket_luan == 'Bền với FE tháng'].iterrows()) or "không có")
                   + ". Mất khi dùng FE tháng: " + ("; ".join(f"{x.mat_hang} {x.bien}→{x.Y}" for _, x in mfe[mfe.ket_luan == 'Mất khi dùng FE tháng'].iterrows()) or "không có")
                   + ". Chỉ có ý nghĩa với FE tháng: " + ("; ".join(f"{x.mat_hang} {x.bien}→{x.Y} (q={x.q_BH_FE_thang:.3g})" for _, x in mfe[mfe.ket_luan == 'Chỉ có ý nghĩa với FE tháng'].iterrows()) or "không có"),
         bang_chung="tables/04_kiem_tra_fe_thang.csv", ho_tro_thong_ke="OLS HAC + 11 biến giả tháng, BH-FDR",
         loai="Phân tích độ nhạy", do_tin_cay="Trung bình–cao",
         han_che="FE tháng không loại được chu kỳ khác (ví dụ chu kỳ nhiều năm)", buoc_tiep="—", du_lieu="weekly", n="1167"),
    dict(ID="F22", cau_hoi="CH5", bien_nhom="Tương tác vol × mùa vụ (|r|)",
         phat_hien="; ".join(f"{m}: Wald chung p = {g.p_Wald_chung.iloc[0]:.3g}" for m, g in inter_t.groupby("mat_hang")),
         bang_chung="tables/04_tuong_tac_vol_mua_vu.csv", ho_tro_thong_ke="Wald HAC cho các số hạng tương tác", loai="Đã kiểm định",
         do_tin_cay="Trung bình", han_che="Nhóm thụ phấn nhỏ", buoc_tiep="ANOVA A3", du_lieu="weekly", n="1167"),
    dict(ID="F23", cau_hoi="CH5", bien_nhom="PCA khối thời tiết",
         phat_hien="Số thành phần cần để đạt 80% phương sai: " + "; ".join(f"{k} {v}" for k, v in n80.items())
                   + ". Thay 5 biến thời tiết bằng 3 PC: " + "; ".join(f"{x.mat_hang} {x.Y}: p = {x.p:.3g} (5 biến gốc p = {x.p_khoi_thoi_tiet_5_bien_goc:.3g})"
                                                                     for _, x in pca_test.iterrows()),
         bang_chung="tables/04_pca_*.csv; H16", ho_tro_thong_ke="PCA (fit trên 70% đầu) + Wald HAC", loai="Khám phá + độ bền",
         do_tin_cay="Trung bình", han_che="PC khó diễn giải; tuyến tính", buoc_tiep="—", du_lieu="weekly", n="1167"),
]
pd.DataFrame(findings).to_csv(pc.OUT / "findings_04.csv", index=False)
pd.DataFrame(findings)[["ID", "phat_hien"]]
