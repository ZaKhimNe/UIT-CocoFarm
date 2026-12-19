# %% [markdown]
# # 07 — Dự báo |r| tuần tới bằng hồi quy tuyến tính và giải thích thang đo (CH4)
#
# **Biến cần dự báo:** `absr_pct` = |r| tuần kế tiếp (%), weekly, từng mặt hàng.
# **X:** 19 biến trong `pc.SELECTED_X` + biến giả mùa vụ (`pc.season_group`), giống notebook 04.
# **Chia theo thời gian (không xáo trộn):** train = các tuần có `Date ≤ pc.train_cut(df)` (816 tuần), test = 351 tuần còn lại.
# X được chuẩn hóa bằng trung bình và độ lệch chuẩn **của train**.
#
# | Mô hình | Cách dự báo mỗi tuần test |
# |---|---|
# | Đường trung bình | Trung bình `absr_pct` của train (một hằng số) |
# | Naive | `absr_pct` của dòng liền trước (đã biết tại t) |
# | Hồi quy tuyến tính | `LinearRegression` (scikit-learn) fit trên train |
# | LSTM (tùy chọn) | Chuỗi 8 tuần của X; 15% cuối train làm validation; dừng sớm. Bỏ qua nếu máy không có PyTorch |
#
# **Thang đo:** MAE, RMSE (đơn vị: điểm %), R² ngoài mẫu = 1 − Σ(y − ŷ)² / Σ(y − trung bình train)² (tự tính, không dùng `r2_score`).

# %%
import sys
from pathlib import Path
here = Path.cwd().resolve()
sys.path.insert(0, str(next(p for p in [here, *here.parents, here / "phan-tich-du-lieu" / "thong_ke"]
                            if (p / "pda_common.py").exists())))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import pda_common as pc

COL = pc.set_style()
pd.set_option("display.width", 200)
CROPS = {"coffee": "Cà phê", "corn": "Ngô"}

# %% [markdown]
# ## 1. Chuẩn bị dữ liệu (giống notebook 04)

# %%
def prepare(crop):
    df = pc.load(f"{crop}_weekly")
    allx = [x for g in pc.selected_x(df).values() for x in g]
    assert len(allx) == 19, allx
    is_train = (df["Date"] <= pc.train_cut(df)).values
    mu, sd = df.loc[is_train, allx].mean(), df.loc[is_train, allx].std()
    Z = (df[allx] - mu) / sd
    S = pd.get_dummies(pc.season_group(df), prefix="season", drop_first=True, dtype=float)
    X = pd.concat([Z, S], axis=1)
    return df, X, is_train

prep = {c: prepare(c) for c in CROPS}
pd.DataFrame({CROPS[c]: {"n_train": int(t.sum()), "n_test": int((~t).sum()), "so_cot_X": X.shape[1],
                         "train_den": str(df.Date[t].max().date()), "test_tu": str(df.Date[~t].min().date())}
              for c, (df, X, t) in prep.items()})

# %% [markdown]
# ## 2. Ba mô hình chính: đường trung bình, naive, hồi quy tuyến tính

# %%
pred_parts = []
for crop, (df, X, tr) in prep.items():
    y = df["absr_pct"].values
    reg = LinearRegression().fit(X.values[tr], y[tr])
    out = pd.DataFrame({
        "Date": df["Date"][~tr].dt.strftime("%Y-%m-%d").values,
        "mat_hang": CROPS[crop],
        "y_that": y[~tr],
        "du_bao_trung_binh": y[tr].mean(),
        "du_bao_naive": df["absr_pct"].shift(1).values[~tr],      # tuần liền trước (dòng đầu test dùng dòng cuối train)
        "du_bao_hoi_quy": reg.predict(X.values[~tr]),
    })
    pred_parts.append(out)
pred = pd.concat(pred_parts, ignore_index=True)
assert pred.drop(columns=["Date", "mat_hang"]).notna().all().all()
pred.groupby("mat_hang").head(3)

# %% [markdown]
# ## 3. LSTM (tùy chọn)
# Chuỗi đầu vào: X của 8 tuần liền nhau (t−7 … t) → dự báo |r| sau t. Validation = 15% cuối của train (theo thời gian).
# Dừng sớm theo MSE validation (patience 25). Seed cố định; kết quả có thể lệch rất nhỏ giữa các máy/phiên bản PyTorch.

# %%
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("Không có PyTorch → bỏ qua LSTM. Cài bằng: pip install torch")

SEQ, VAL_FRAC = 8, 0.15

def run_lstm(df, X, tr, seed=pc.SEED):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(1)
    Xv, y = X.values.astype(np.float32), df["absr_pct"].values.astype(np.float32)
    n_tr = int(tr.sum())
    ym, ys = y[:n_tr].mean(), y[:n_tr].std()
    yz = (y - ym) / ys
    idx = np.arange(SEQ - 1, len(y))                          # chỉ số tuần t (chuỗi kết thúc tại t)
    seqs = np.stack([Xv[i - SEQ + 1:i + 1] for i in idx])
    tr_idx = idx[idx < n_tr]
    n_val = int(round(len(tr_idx) * VAL_FRAC))
    fit_i, val_i, te_i = tr_idx[:-n_val], tr_idx[-n_val:], idx[idx >= n_tr]
    pos = {t: k for k, t in enumerate(idx)}
    T = lambda ii: torch.tensor(seqs[[pos[i] for i in ii]])
    Xf, Xva, Xte = T(fit_i), T(val_i), T(te_i)
    yf, yva = torch.tensor(yz[fit_i]), torch.tensor(yz[val_i])

    class Net(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.lstm = torch.nn.LSTM(d, 16, batch_first=True)
            self.drop = torch.nn.Dropout(0.2)
            self.out = torch.nn.Linear(16, 1)
        def forward(self, x):
            h, _ = self.lstm(x)
            return self.out(self.drop(h[:, -1])).squeeze(-1)

    net = Net(Xv.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    best, best_state, wait, hist = np.inf, None, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(400):
        net.train()
        perm = torch.randperm(len(Xf), generator=g)
        for b in range(0, len(Xf), 32):
            bi = perm[b:b + 32]
            opt.zero_grad(); loss = loss_fn(net(Xf[bi]), yf[bi]); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = loss_fn(net(Xva), yva).item()
        hist.append(vl)
        if vl < best - 1e-5:
            best, best_state, wait = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 25:
                break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        p = net(Xte).numpy() * ys + ym
    return p, {"so_epoch": len(hist), "epoch_tot_nhat": int(np.argmin(hist)) + 1, "val_MSE_chuan_hoa": best,
               "n_fit": len(fit_i), "n_val": len(val_i), "val_tu": str(df.Date.iloc[val_i[0]].date())}

lstm_info = {}
if HAS_TORCH:
    lstm_cols = []
    for crop, (df, X, tr) in prep.items():
        p, info = run_lstm(df, X, tr)
        assert len(p) == int((~tr).sum())
        lstm_cols.append(p)
        lstm_info[CROPS[crop]] = info
    pred["du_bao_lstm"] = np.concatenate(lstm_cols)
pd.DataFrame(lstm_info)

# %% [markdown]
# ## 4. Thang đo: MAE, RMSE, R² ngoài mẫu

# %%
models = {"Đường trung bình": "du_bao_trung_binh", "Naive": "du_bao_naive", "Hồi quy tuyến tính": "du_bao_hoi_quy"}
if "du_bao_lstm" in pred:
    models["LSTM"] = "du_bao_lstm"
rows = []
for crop, (df, X, tr) in prep.items():
    ybar_train = df["absr_pct"].values[tr].mean()
    p = pred[pred.mat_hang == CROPS[crop]]
    y = p["y_that"].values
    sst = ((y - ybar_train) ** 2).sum()
    for name, col in models.items():
        e = y - p[col].values
        rows.append({"mat_hang": CROPS[crop], "mo_hinh": name, "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
                     "R2_ngoai_mau": 1 - (e ** 2).sum() / sst})
metrics = pd.DataFrame(rows)

# Kiểm tra theo thẻ việc: đường trung bình R² = 0; hồi quy khớp 04_ngoai_mau.csv (−0,019 cà phê, +0,044 ngô)
ref = pd.read_csv(pc.TAB / "04_ngoai_mau.csv").query("Y == 'absr_pct'").set_index("mat_hang")["R2_ngoai_mau"]
m = metrics.set_index(["mat_hang", "mo_hinh"])["R2_ngoai_mau"]
assert np.allclose(metrics.loc[metrics.mo_hinh == "Đường trung bình", "R2_ngoai_mau"], 0, atol=1e-12)
for mh, expect in {"Cà phê": -0.019, "Ngô": 0.044}.items():
    got = m[(mh, "Hồi quy tuyến tính")]
    assert round(got, 3) == expect and abs(got - ref[mh]) < 5e-4, (mh, got, ref[mh])
print("Kiểm tra đạt: R² đường trung bình = 0; hồi quy khớp 04_ngoai_mau.csv:",
      {mh: round(m[(mh, "Hồi quy tuyến tính")], 4) for mh in CROPS.values()})

pred.to_csv(pc.TAB / "07_du_bao_test.csv", index=False, float_format="%.6f")
pc.save_table(metrics, "07_thang_do")
metrics.round(4)

# %% [markdown]
# ## 5. Biểu đồ dự báo trên giai đoạn test

# %%
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
style = {"du_bao_trung_binh": ("Đường trung bình", COL["neutral"], "--"), "du_bao_naive": ("Naive", "#9AA5AE", "-"),
         "du_bao_hoi_quy": ("Hồi quy tuyến tính", COL["accent"], "-"), "du_bao_lstm": ("LSTM", COL["bad"], "-")}
for ax, crop in zip(axes, CROPS):
    p = pred[pred.mat_hang == CROPS[crop]]
    d = pd.to_datetime(p.Date)
    ax.plot(d, p.y_that, color=COL[crop], lw=1, alpha=0.9, label="|r| thực tế")
    for col, (lab, c, ls) in style.items():
        if col in p:
            mm = metrics[(metrics.mat_hang == CROPS[crop]) & (metrics.mo_hinh == lab)].iloc[0]
            ax.plot(d, p[col], color=c, ls=ls, lw=1.6 if col != "du_bao_naive" else 0.8,
                    alpha=0.95 if col != "du_bao_naive" else 0.6,
                    label=f"{lab} (MAE {mm.MAE:.2f}, RMSE {mm.RMSE:.2f}, R² {mm.R2_ngoai_mau:+.3f})")
    ax.set_title(f"{CROPS[crop]} (n test = {len(p)} tuần)")
    ax.set_ylabel("|r| tuần kế tiếp (%)")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
axes[1].set_xlabel("Tuần (nhãn thứ Hai)")
fig.suptitle("Hình 19. Dự báo |r| tuần kế tiếp trên giai đoạn test (2020–2026): thực tế và các mô hình", y=1.0)
_df, _X, _tr = prep["coffee"]
fig.text(0, -0.03, f"Train: các tuần đến {_df.Date[_tr].max().date()} ({int(_tr.sum())} tuần); test: {int((~_tr).sum())} tuần sau đó. "
         "MAE, RMSE theo điểm %. " + pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H19_du_bao_test")
plt.show()

# %% [markdown]
# ## 6. Số liệu minh họa cho phần trả lời

# %%
mt = metrics.set_index(["mat_hang", "mo_hinh"])
ill = []
for mh in CROPS.values():
    base = mt.loc[(mh, "Đường trung bình")]
    for mo in [m_ for m_ in models if m_ != "Đường trung bình"]:
        r = mt.loc[(mh, mo)]
        ill.append({"mat_hang": mh, "mo_hinh": mo, "MAE_thap_hon_duong_TB": r.MAE < base.MAE,
                    "R2_ngoai_mau": r.R2_ngoai_mau, "RMSE/MAE": r.RMSE / r.MAE})
ill = pd.DataFrame(ill)
p = pred.copy()
ill_extra = {mh: {"trung_binh_train": prep[c][0]["absr_pct"].values[prep[c][2]].mean(),
                  "trung_vi_train": np.median(prep[c][0]["absr_pct"].values[prep[c][2]]),
                  "trung_binh_test": p[p.mat_hang == mh].y_that.mean(),
                  "so_tuan_test_y=0": int((p[p.mat_hang == mh].y_that < 1e-9).sum())}
             for c, mh in CROPS.items()}
display(pd.DataFrame(ill_extra).T.round(3)) if "display" in dir() else print(pd.DataFrame(ill_extra).T.round(3))
ill.round(3)

# %% [markdown]
# ## 7. Trả lời câu hỏi
#
# **1. MAE = 2,1 nghĩa là gì? Đơn vị là gì?**
# MAE (sai số tuyệt đối trung bình) = trung bình của |y − ŷ| trên các tuần test. MAE = 2,1 nghĩa là, tính trung bình, dự báo lệch
# khỏi |r| thực tế **2,1 điểm phần trăm** mỗi tuần (ví dụ thực tế 3,0% mà dự báo 0,9% hoặc 5,1%). Đơn vị của MAE trùng đơn vị
# của biến cần dự báo, ở đây là **điểm %** (vì `absr_pct` đã nhân 100); không phải "%" của sai số tương đối.
#
# **2. Vì sao RMSE luôn ≥ MAE? RMSE lớn hơn MAE nhiều nói lên điều gì?**
# RMSE = √(trung bình e²), MAE = trung bình |e|. Theo bất đẳng thức giữa trung bình bậc hai và trung bình cộng (hay Jensen),
# √(trung bình e²) ≥ trung bình |e|, dấu bằng chỉ khi mọi |e| bằng nhau. RMSE bình phương sai số trước khi lấy trung bình nên
# phạt rất nặng các tuần sai lớn. Khi RMSE lớn hơn MAE nhiều (tỷ số RMSE/MAE xa 1; với sai số chuẩn thì ≈ 1,25), sai số **không
# đều**: phần lớn tuần sai vừa phải nhưng có một số tuần sai rất lớn. Đây là trường hợp của |r| — đuôi dày, có những tuần
# biến động cực mạnh mà không mô hình nào đoán trước được (xem cột `RMSE/MAE` ở bảng trên).
#
# **3. R² ngoài mẫu = 0 nghĩa là gì? Bằng −0,05 nghĩa là gì?**
# R² ngoài mẫu so tổng bình phương sai số của mô hình với của **đường trung bình** (luôn dự báo bằng trung bình train).
# R² = 0: mô hình sai **đúng bằng** đường trung bình, không thêm thông tin gì. R² = −0,05: tổng bình phương sai số của mô hình
# **lớn hơn 5%** so với đường trung bình, tức mô hình **kém hơn** cách đoán đơn giản nhất. R² > 0 mới có nghĩa mô hình tốt hơn
# đường trung bình. (R² ngoài mẫu có thể âm, khác với R² trong mẫu của OLS có hằng số luôn ≥ 0.)
#
# **4. Vì sao đường trung bình lấy trung bình của train, không lấy của test?**
# Vì tại thời điểm dự báo, các tuần test **chưa xảy ra**: trung bình của test là thông tin tương lai. Dùng nó sẽ là rò rỉ dữ liệu
# và tạo một mốc so sánh "biết trước đáp án" mà không ai có được trong thực tế. Trung bình train là thứ thật sự biết được, nên
# là mốc công bằng. Cũng vì vậy công thức R² ngoài mẫu ở đây dùng trung bình train ở mẫu số (khác `r2_score` của scikit-learn,
# vốn dùng trung bình của chính tập test).
#
# **5. Vì sao không dùng MAPE hay Accuracy?**
# * **MAPE** = trung bình |y − ŷ| / |y|. |r| có những tuần rất gần 0 (giá gần như đứng yên), khi đó chia cho số rất nhỏ làm
#   MAPE phình to vô nghĩa (và không xác định nếu y = 0). MAPE cũng phạt dự báo cao và thấp không cân xứng.
# * **Accuracy** dành cho bài toán phân loại (đúng/sai một nhãn). Ở đây biến cần dự báo là **số liên tục** (độ lớn biến động
#   tính bằng điểm %), nên dùng thang đo sai số liên tục: MAE, RMSE, R² ngoài mẫu.
#
# **6. Mô hình có MAE thấp hơn đường trung bình mà R² ngoài mẫu vẫn âm được không? Vì sao?**
# **Được.** R² ngoài mẫu dựa trên **bình phương** sai số (giống RMSE), còn MAE dựa trên **giá trị tuyệt đối**. Một mô hình có thể
# sai ít hơn ở đa số tuần (MAE nhỏ hơn) nhưng sai rất lớn ở vài tuần, và vì bình phương phạt nặng các tuần đó, tổng bình phương sai
# số vẫn lớn hơn đường trung bình → R² < 0. Ngoài ra, trung bình là giá trị tối ưu cho sai số bình phương, còn **trung vị** mới tối
# ưu cho sai số tuyệt đối; với |r| lệch phải (trung vị < trung bình), một dự báo nằm gần trung vị dễ có MAE thấp hơn đường trung
# bình nhưng bình phương sai số lại lớn hơn. Bảng ở mục 6 cho biết trường hợp này có xảy ra với các mô hình của nhóm hay không.
