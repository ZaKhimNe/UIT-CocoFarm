# %% [markdown]
# # 09 — Thang đo có trọng số (Score_w) và biến quan trọng (CH4)
#
# Tham khảo metric của cuộc thi Kaggle "Hedge fund – Time series forecasting"
# (https://www.kaggle.com/competitions/ts-forecasting/overview):
#
# Score_w = √( 1 − clip( Σ w·(y − ŷ)² / Σ w·(y − mốc)², 0, 1 ) )
#
# | Target | Mốc trong mẫu số | Lý do |
# |---|---|---|
# | r (hướng giá) | 0 | Giữ nguyên công thức Kaggle: so với việc không dự báo gì |
# | \|r\| (độ lớn biến động) | Trung bình \|r\| của train | \|r\| luôn dương, so với 0 thì đoán hằng số cũng được điểm cao |
#
# Khi w = 1, Score_w với target \|r\| = √max(R² ngoài mẫu, 0) của notebook 07.
#
# **Trọng số "tuần cần thiết"** (chỉ dùng thông tin có tại tuần t):
# * w × 2 nếu tuần thuộc giai đoạn rủi ro mùa vụ: ngô tháng 7 (thụ phấn); cà phê tháng 6–8 (sương giá Brazil) và 9–11 (ra hoa).
# * w × 2 nếu tuần đang ở chế độ biến động **Cao** (`pc.vol_regime`, tam phân vị mở rộng của `volatility_20d`).
# * Không thuộc điều kiện nào: w = 1; thuộc một điều kiện: w = 2; cả hai: w = 4.
# * Độ nhạy: w = |r| thật của tuần đó. Bản này nhìn tương lai nên **chỉ dùng để chấm điểm**, không dùng để train.
#
# Dữ liệu, X và cách chia train/test giống hệt notebook 07 (train 816 tuần, test 351 tuần).
# Ngoài Score_w (bị cắt về 0 khi mô hình kém hơn mốc), bảng còn ghi R²_w = 1 − Σw(y − ŷ)² / Σw(y − mốc)² **không cắt**
# để so được thứ hạng giữa các mô hình có Score_w = 0.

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
TARGETS = {"absr_pct": "|r|", "r_pct": "r"}
N_REP = 30                                   # số lần xáo trộn mỗi biến
K_GRID = np.round(np.linspace(0, 1, 11), 1)  # hệ số shrinkage
VAL_FRAC = 0.15                              # 15% cuối của train để chọn k (giống validation của LSTM ở notebook 07)

# %% [markdown]
# ## 1. Dữ liệu, X và trọng số w

# %%
def prepare(crop):
    """Giống hệt notebook 07: 19 biến SELECTED_X chuẩn hóa theo train + biến giả mùa vụ."""
    df = pc.load(f"{crop}_weekly")
    groups = pc.selected_x(df)
    allx = [x for g in groups.values() for x in g]
    assert len(allx) == 19, allx
    is_train = (df["Date"] <= pc.train_cut(df)).values
    mu, sd = df.loc[is_train, allx].mean(), df.loc[is_train, allx].std()
    Z = (df[allx] - mu) / sd
    S = pd.get_dummies(pc.season_group(df), prefix="season", drop_first=True, dtype=float)
    X = pd.concat([Z, S], axis=1)
    return df, X, is_train, groups


def make_weights(df, crop):
    """w chỉ dùng tháng của tuần t và chế độ biến động tại t. Hàm dùng chung ở pda_common (notebook 08 cũng xuất cột w)."""
    assert df.attrs["crop"] == crop
    return pc.need_weight(df)


prep = {}
for crop in CROPS:
    df, X, tr, groups = prepare(crop)
    W = make_weights(df, crop)
    prep[crop] = dict(df=df, X=X, tr=tr, groups=groups, W=W)

# Kiểm tra: w chỉ nhận 1, 2, 4. Ghi chú: cờ cal_is_pollination của dataset còn đánh dấu thêm tuần đầu tháng 8
# (tuần có ngày của tháng 7); thẻ việc chốt theo tháng của tuần t nên ở đây dùng tháng, lệch nhau tối đa 1 tuần mỗi năm.
for crop, P in prep.items():
    assert P["W"]["w"].isin([1, 2, 4]).all()
_corn = prep["corn"]
print("Ngô: số tuần cờ thụ phấn = 1 nhưng không thuộc tháng 7:",
      int(((_corn["df"]["cal_is_pollination"] == 1) & ~_corn["W"]["mua_vu_rui_ro"]).sum()))

phan_bo_w = []
for crop, P in prep.items():
    for phan, m in [("train", P["tr"]), ("test", ~P["tr"])]:
        vc = P["W"].loc[m, "w"].value_counts().reindex([1.0, 2.0, 4.0], fill_value=0)
        phan_bo_w.append({"mat_hang": CROPS[crop], "phan": phan, "n": int(m.sum()),
                          "w=1": int(vc[1.0]), "w=2": int(vc[2.0]), "w=4": int(vc[4.0]),
                          "ty_trong_w>1": float((P["W"].loc[m, "w"] > 1).mean()),
                          "w_trung_binh": float(P["W"].loc[m, "w"].mean())})
phan_bo_w = pd.DataFrame(phan_bo_w)
pc.save_table(phan_bo_w, "09_phan_bo_trong_so")
phan_bo_w.round(3)

# %% [markdown]
# ## 2. Hàm Score_w

# %%
def r2_w(y, yhat, w, baseline):
    """1 − Σw(y − ŷ)² / Σw(y − mốc)², không cắt."""
    y, yhat, w = map(np.asarray, (y, yhat, w))
    return float(1 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - baseline) ** 2))


def score_w(y, y_hat, w, baseline):
    """Score_w = √(1 − clip(Σw(y − ŷ)² / Σw(y − mốc)², 0, 1)). baseline = 0 cho r, trung bình train cho |r|."""
    y, y_hat, w = map(np.asarray, (y, y_hat, w))
    ratio = np.sum(w * (y - y_hat) ** 2) / np.sum(w * (y - baseline) ** 2)
    return float(np.sqrt(1 - np.clip(ratio, 0, 1)))


# Kiểm tra nhanh trên số giả: dự báo đúng → 1; dự báo bằng mốc → 0; kém hơn mốc → 0
_y = np.array([1.0, 3.0, 2.0]); _w = np.array([1.0, 2.0, 4.0])
assert score_w(_y, _y, _w, 2.0) == 1.0 and score_w(_y, np.full(3, 2.0), _w, 2.0) == 0.0
assert score_w(_y, np.array([5.0, 0.0, 9.0]), _w, 2.0) == 0.0

# %% [markdown]
# ## 3. Kiểm tra: với w = 1, Score_w = √max(R² ngoài mẫu, 0) của `07_thang_do.csv`

# %%
pred07 = pd.read_csv(pc.TAB / "07_du_bao_test.csv")
thang_do07 = pd.read_csv(pc.TAB / "07_thang_do.csv").set_index(["mat_hang", "mo_hinh"])
MODELS_07 = {"Đường trung bình": "du_bao_trung_binh", "Naive": "du_bao_naive",
             "Hồi quy tuyến tính": "du_bao_hoi_quy", "LSTM": "du_bao_lstm"}
MODELS_07 = {k: v for k, v in MODELS_07.items() if v in pred07}
if "LSTM" not in MODELS_07:
    print("07_du_bao_test.csv không có cột LSTM (máy chạy notebook 07 không có PyTorch) → chỉ chấm 3 mô hình.")

kiem_tra = []
for crop, P in prep.items():
    df, tr = P["df"], P["tr"]
    p = pred07[pred07.mat_hang == CROPS[crop]].reset_index(drop=True)
    assert (p["Date"].values == df.loc[~tr, "Date"].dt.strftime("%Y-%m-%d").values).all(), "lệch thứ tự tuần test"
    assert np.allclose(p["y_that"].values, df.loc[~tr, "absr_pct"].values, atol=1e-5)
    ybar = df.loc[tr, "absr_pct"].mean()
    for mo, col in MODELS_07.items():
        s1 = score_w(p["y_that"], p[col], np.ones(len(p)), ybar)
        r2 = thang_do07.loc[(CROPS[crop], mo), "R2_ngoai_mau"]
        kiem_tra.append({"mat_hang": CROPS[crop], "mo_hinh": mo, "R2_ngoai_mau_07": r2,
                         "can_max_R2_0": np.sqrt(max(r2, 0)), "score_w_voi_w_bang_1": s1})
kiem_tra = pd.DataFrame(kiem_tra)
# 07_thang_do.csv làm tròn 4 chữ số → sai lệch cho phép 1e-3 sau khi lấy căn
assert np.allclose(kiem_tra["can_max_R2_0"], kiem_tra["score_w_voi_w_bang_1"], atol=1e-3), kiem_tra
print("Kiểm tra đạt: với w = 1, Score_w khớp √max(R² ngoài mẫu, 0) của 07_thang_do.csv cho mọi mô hình.")
kiem_tra.round(4)

# %% [markdown]
# ## 4. Dự báo trên test cho hai target
#
# * **|r|**: lấy nguyên các dự báo của notebook 07 (`07_du_bao_test.csv`), thêm hai mô hình mới:
#   * **Hồi quy có trọng số**: `LinearRegression` fit với `sample_weight = √(w + 1)`.
#   * **Hồi quy + shrinkage**: ŷ_mới = ȳ_train + k·(ŷ_có_trọng_số − ȳ_train). k chọn trên 15% cuối của train
#     (fit lại hồi quy có trọng số trên 85% đầu, chọn k cho R²_w cao nhất trên 15% cuối; hòa thì lấy k nhỏ hơn), không nhìn test.
# * **r** (mốc 0): đường trung bình (trung bình r của train), naive (r của tuần liền trước, đã biết tại t),
#   hồi quy tuyến tính và hồi quy có trọng số với cùng X. Không chạy LSTM cho r.

# %%
def fit_lr(X, y, sample_weight=None):
    return LinearRegression().fit(X, y, sample_weight=sample_weight)


pred_rows, shrink_rows, fitted = [], [], {}
for crop, P in prep.items():
    df, X, tr, W = P["df"], P["X"].values, P["tr"], P["W"]["w"].values
    sw = np.sqrt(W + 1)
    for target in TARGETS:
        y = df[target].values
        ybar = y[tr].mean()
        reg = fit_lr(X[tr], y[tr])
        reg_w = fit_lr(X[tr], y[tr], sw[tr])
        fitted[(target, crop)] = reg_w
        out = pd.DataFrame({"Date": df["Date"][~tr].dt.strftime("%Y-%m-%d").values, "target": target,
                            "mat_hang": CROPS[crop], "y_that": y[~tr], "w": W[~tr]})
        if target == "absr_pct":
            p = pred07[pred07.mat_hang == CROPS[crop]].reset_index(drop=True)
            for mo, col in MODELS_07.items():
                out[mo] = p[col].values
            assert np.allclose(out["Hồi quy tuyến tính"], reg.predict(X[~tr]), atol=1e-5)  # cùng mô hình với 07
            # CSV của 07 làm tròn 6 chữ số; đường trung bình phải đúng bằng mốc, nếu không √(1 − tỉ số) ≈ 1e-4 thay vì 0
            assert np.allclose(out["Đường trung bình"], ybar, atol=1e-5)
            out["Đường trung bình"] = ybar
            out["Hồi quy có trọng số"] = reg_w.predict(X[~tr])
            # Chọn k trên 15% cuối của train
            idx_tr = np.flatnonzero(tr)
            n_val = int(round(len(idx_tr) * VAL_FRAC))
            fit_i, val_i = idx_tr[:-n_val], idx_tr[-n_val:]
            reg_fit = fit_lr(X[fit_i], y[fit_i], sw[fit_i])
            ybar_fit = y[fit_i].mean()
            p_val = reg_fit.predict(X[val_i])
            for k in K_GRID:
                yk = ybar_fit + k * (p_val - ybar_fit)
                shrink_rows.append({"mat_hang": CROPS[crop], "k": k, "n_fit": len(fit_i), "n_val": n_val,
                                    "val_tu": str(df["Date"].iloc[val_i[0]].date()),
                                    "R2_w_val": r2_w(y[val_i], yk, W[val_i], ybar_fit),
                                    "score_w_val": score_w(y[val_i], yk, W[val_i], ybar_fit)})
            sv = pd.DataFrame([r for r in shrink_rows if r["mat_hang"] == CROPS[crop]])
            k_best = float(sv.loc[sv["R2_w_val"].idxmax(), "k"])   # idxmax lấy k nhỏ nhất khi hòa
            P["k"] = k_best
            out["Hồi quy + shrinkage"] = ybar + k_best * (out["Hồi quy có trọng số"] - ybar)
        else:
            out["Đường trung bình"] = ybar
            out["Naive"] = df[target].shift(1).values[~tr]
            out["Hồi quy tuyến tính"] = reg.predict(X[~tr])
            out["Hồi quy có trọng số"] = reg_w.predict(X[~tr])
        pred_rows.append(out)

# %% [markdown]
# ## 4b. LSTM có trọng số (target |r|)
#
# Giữ nguyên cấu hình LSTM của notebook 07 (chuỗi 8 tuần, 16 đơn vị, dropout 0,2, Adam lr 1e-3, weight decay 1e-4,
# batch 32, tối đa 400 epoch, dừng sớm patience 25 theo loss validation trên 15% cuối train, cùng seed). Thay đổi duy nhất:
# sai số bình phương của từng tuần được nhân với `sqrt(w + 1)` trong hàm loss, ở cả lúc train và lúc tính loss validation
# để dừng sớm. Kiểm tra trước: chạy cùng hàm với mọi trọng số = 1 phải ra đúng dự báo LSTM của `07_du_bao_test.csv`.

# %%
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("Không có PyTorch → bỏ qua LSTM có trọng số. Cài bằng: pip install torch")

SEQ = 8


def run_lstm(df, X, tr, sample_w=None, seed=pc.SEED):
    """Bản sao run_lstm của notebook 07, thêm sample_w: trọng số từng tuần nhân vào sai số bình phương trong loss."""
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(1)
    Xv, y = X.values.astype(np.float32), df["absr_pct"].values.astype(np.float32)
    sw = np.ones(len(y), dtype=np.float32) if sample_w is None else np.asarray(sample_w, dtype=np.float32)
    n_tr = int(tr.sum())
    ym, ys = y[:n_tr].mean(), y[:n_tr].std()
    yz = (y - ym) / ys
    idx = np.arange(SEQ - 1, len(y))
    seqs = np.stack([Xv[i - SEQ + 1:i + 1] for i in idx])
    tr_idx = idx[idx < n_tr]
    n_val = int(round(len(tr_idx) * VAL_FRAC))
    fit_i, val_i, te_i = tr_idx[:-n_val], tr_idx[-n_val:], idx[idx >= n_tr]
    pos = {t: k for k, t in enumerate(idx)}
    T = lambda ii: torch.tensor(seqs[[pos[i] for i in ii]])
    Xf, Xva, Xte = T(fit_i), T(val_i), T(te_i)
    yf, yva = torch.tensor(yz[fit_i]), torch.tensor(yz[val_i])
    wf, wva = torch.tensor(sw[fit_i]), torch.tensor(sw[val_i])

    class Net(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.lstm = torch.nn.LSTM(d, 16, batch_first=True)
            self.drop = torch.nn.Dropout(0.2)
            self.out = torch.nn.Linear(16, 1)
        def forward(self, x):
            h, _ = self.lstm(x)
            return self.out(self.drop(h[:, -1])).squeeze(-1)

    def loss_fn(pred, target, weight):
        return (weight * (pred - target) ** 2).mean()

    net = Net(Xv.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, wait, hist = np.inf, None, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(400):
        net.train()
        perm = torch.randperm(len(Xf), generator=g)
        for b in range(0, len(Xf), 32):
            bi = perm[b:b + 32]
            opt.zero_grad(); loss = loss_fn(net(Xf[bi]), yf[bi], wf[bi]); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = loss_fn(net(Xva), yva, wva).item()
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
    return p, {"so_epoch": len(hist), "epoch_tot_nhat": int(np.argmin(hist)) + 1, "val_loss_chuan_hoa": best}


lstm_w_info = {}
if HAS_TORCH and "LSTM" in MODELS_07:
    for out in pred_rows:
        if out["target"].iloc[0] != "absr_pct":
            continue
        crop = [c for c in CROPS if CROPS[c] == out["mat_hang"].iloc[0]][0]
        P = prep[crop]
        p1, _ = run_lstm(P["df"], P["X"], P["tr"])                      # kiểm tra: w = 1 → đúng LSTM của 07
        assert np.allclose(p1, out["LSTM"].values, atol=1e-4), "LSTM với w = 1 không khớp notebook 07"
        pw, info = run_lstm(P["df"], P["X"], P["tr"], sample_w=np.sqrt(P["W"]["w"].values + 1))
        out["LSTM có trọng số"] = pw
        lstm_w_info[CROPS[crop]] = info
    print("Kiểm tra đạt: LSTM với mọi trọng số = 1 khớp dự báo LSTM của notebook 07.")
pd.DataFrame(lstm_w_info)

# %%
shrink = pd.DataFrame(shrink_rows)
shrink["k_chon"] = shrink.apply(lambda r: r["k"] == prep[[c for c in CROPS if CROPS[c] == r["mat_hang"]][0]]["k"], axis=1)
pc.save_table(shrink, "09_shrinkage")
print({CROPS[c]: P["k"] for c, P in prep.items()})
shrink.pivot(index="k", columns="mat_hang", values="R2_w_val").round(4)

# %% [markdown]
# ## 5. Chấm điểm: Score không trọng số, Score_w, Score_w theo |r| thật

# %%
score_rows = []
for out in pred_rows:
    target, mh = out["target"].iloc[0], out["mat_hang"].iloc[0]
    crop = [c for c in CROPS if CROPS[c] == mh][0]
    P = prep[crop]
    base = P["df"].loc[P["tr"], target].mean() if target == "absr_pct" else 0.0
    y, w, w_y = out["y_that"].values, out["w"].values, np.abs(out["y_that"].values)
    one = np.ones(len(y))
    for mo in [c for c in out.columns if c not in ("Date", "target", "mat_hang", "y_that", "w")]:
        yh = out[mo].values
        score_rows.append({"target": TARGETS[target], "mat_hang": mh, "mo_hinh": mo,
                           "score_khong_trong_so": score_w(y, yh, one, base),
                           "score_w": score_w(y, yh, w, base),
                           "score_w_theo_y": score_w(y, yh, w_y, base),
                           "R2_khong_trong_so": r2_w(y, yh, one, base),
                           "R2_w": r2_w(y, yh, w, base),
                           "R2_w_theo_y": r2_w(y, yh, w_y, base),
                           "MAE": float(np.mean(np.abs(y - yh))), "RMSE": float(np.sqrt(np.mean((y - yh) ** 2))),
                           "moc_mau_so": base,
                           "k_shrinkage": P["k"] if mo == "Hồi quy + shrinkage" else np.nan,
                           "n_test": len(y)})
scores = pd.DataFrame(score_rows)
COLS_CARD = ["mat_hang", "mo_hinh", "score_khong_trong_so", "score_w", "score_w_theo_y"]
scores = scores[["target"] + COLS_CARD + [c for c in scores.columns if c not in COLS_CARD + ["target"]]]
pc.save_table(scores, "09_score_w", decimals=6)   # 6 chữ số: tránh làm tròn hai lần khi báo cáo lấy 3 chữ số
pd.concat(pred_rows, ignore_index=True).to_csv(pc.TAB / "09_du_bao_test.csv", index=False, float_format="%.6f")

# Thứ hạng theo R² không trọng số và theo R²_w (không cắt) để thấy trọng số có đổi thứ hạng không
rank = scores.copy()
rank["hang_khong_trong_so"] = rank.groupby(["target", "mat_hang"])["R2_khong_trong_so"].rank(ascending=False, method="min")
rank["hang_w"] = rank.groupby(["target", "mat_hang"])["R2_w"].rank(ascending=False, method="min")
rank["hang_w_theo_y"] = rank.groupby(["target", "mat_hang"])["R2_w_theo_y"].rank(ascending=False, method="min")
rank[["target", "mat_hang", "mo_hinh", "score_khong_trong_so", "score_w", "score_w_theo_y", "R2_khong_trong_so", "R2_w",
      "R2_w_theo_y", "hang_khong_trong_so", "hang_w", "hang_w_theo_y"]].round(4)

# %% [markdown]
# ## 6. Permutation importance theo Score_w
#
# Mô hình được giải thích: **Hồi quy có trọng số** (fit trên toàn bộ train), chọn trước khi xem kết quả test.
# Với mỗi biến trong 19 biến `SELECTED_X`: xáo trộn cột đó trên các tuần test 30 lần (seed cố định), tính lại Score_w,
# lấy mức giảm trung bình so với Score_w gốc. Score_w bị cắt về 0 và lấy căn, nên khi Score_w gốc = 0 mọi mức giảm Score_w
# đều ≤ 0, còn khi Score_w gốc > 0 nhiều biến cùng làm Score_w về 0 (hòa nhau). Vì vậy cột `hang` (và hạng trong từng nửa test)
# **xếp theo mức giảm R²_w** (không cắt) cho cả 4 khung; mức giảm Score_w vẫn được ghi để đối chiếu.
#
# Theo nhóm biến (6 nhóm): xáo trộn **cùng một hoán vị** cho mọi cột của nhóm, giữ quan hệ giữa các biến trong nhóm.
# Độ ổn định: tách test thành hai nửa theo thời gian, tính lại importance trong từng nửa.

# %%
def perm_importance(model, Xte, y, w, base, items, rng, n_rep=N_REP):
    """items: {tên: [chỉ số cột]}. Trả về DataFrame mức giảm Score_w và R²_w (trung bình, độ lệch chuẩn)."""
    yhat0 = model.predict(Xte)
    s0, r0 = score_w(y, yhat0, w, base), r2_w(y, yhat0, w, base)
    rows = []
    for name, cols in items.items():
        ds, dr = [], []
        for _ in range(n_rep):
            perm = rng.permutation(len(y))
            Xp = Xte.copy()
            Xp[:, cols] = Xte[perm][:, cols]
            yp = model.predict(Xp)
            ds.append(s0 - score_w(y, yp, w, base))
            dr.append(r0 - r2_w(y, yp, w, base))
        rows.append({"ten": name, "score_w_goc": s0, "R2_w_goc": r0,
                     "giam_score_w": np.mean(ds), "giam_score_w_sd": np.std(ds, ddof=1),
                     "giam_R2_w": np.mean(dr), "giam_R2_w_sd": np.std(dr, ddof=1)})
    out = pd.DataFrame(rows)
    # Xếp hạng theo mức giảm R²_w (không cắt) cho mọi khung, để 4 khung so được với nhau
    order = out.sort_values("giam_R2_w", ascending=False).index
    out.loc[order, "hang"] = np.arange(1, len(out) + 1)
    out["hang"] = out["hang"].astype(int)
    return out


imp_rows, imp_grp_rows = [], []
for ti, target in enumerate(TARGETS):
    for ci, (crop, P) in enumerate(prep.items()):
        df, X, tr, W, groups = P["df"], P["X"], P["tr"], P["W"]["w"].values, P["groups"]
        Xte, y, w = X.values[~tr], df[target].values[~tr], W[~tr]
        base = df.loc[tr, target].mean() if target == "absr_pct" else 0.0
        model = fitted[(target, crop)]
        colpos = {c: i for i, c in enumerate(X.columns)}
        var_items = {x: [colpos[x]] for g in groups.values() for x in g}
        grp_items = {g: [colpos[x] for x in xs] for g, xs in groups.items()}
        vi = perm_importance(model, Xte, y, w, base, var_items, np.random.default_rng([pc.SEED, ti, ci, 0]))
        gi = perm_importance(model, Xte, y, w, base, grp_items, np.random.default_rng([pc.SEED, ti, ci, 1]))
        half = len(y) // 2
        halves = {}
        for hi, (hname, sl) in enumerate([("nua_dau", slice(0, half)), ("nua_sau", slice(half, None))]):
            halves[hname] = perm_importance(model, Xte[sl], y[sl], w[sl], base, var_items,
                                            np.random.default_rng([pc.SEED, ti, ci, 2 + hi])).set_index("ten")
        vi = vi.set_index("ten")
        for hname, h in halves.items():
            vi[f"giam_score_w_{hname}"] = h["giam_score_w"]
            vi[f"giam_R2_w_{hname}"] = h["giam_R2_w"]
            vi[f"hang_{hname}"] = h["hang"]
        vi["top5_ca_hai_nua"] = (vi["hang_nua_dau"] <= 5) & (vi["hang_nua_sau"] <= 5)
        vi = vi.reset_index().rename(columns={"ten": "bien"})
        g_of = {x: g for g, xs in groups.items() for x in xs}
        vi.insert(0, "target", TARGETS[target]); vi.insert(1, "mat_hang", CROPS[crop])
        vi.insert(2, "mo_hinh", "Hồi quy có trọng số")
        vi.insert(3, "nhom_bien", vi["bien"].map(g_of)); vi.insert(5, "mo_ta", vi["bien"].map(pc.X_LABEL))
        vi["test_nua_dau_den"] = df.loc[~tr, "Date"].iloc[half - 1].strftime("%Y-%m-%d")
        imp_rows.append(vi.sort_values("hang"))
        gi = gi.rename(columns={"ten": "nhom_bien"})
        gi.insert(0, "target", TARGETS[target]); gi.insert(1, "mat_hang", CROPS[crop])
        gi.insert(2, "mo_hinh", "Hồi quy có trọng số")
        gi.insert(4, "so_bien", gi["nhom_bien"].map({g: len(xs) for g, xs in groups.items()}))
        imp_grp_rows.append(gi.sort_values("hang"))

imp = pd.concat(imp_rows, ignore_index=True)
imp_grp = pd.concat(imp_grp_rows, ignore_index=True)
pc.save_table(imp, "09_importance", decimals=5)
pc.save_table(imp_grp, "09_importance_nhom", decimals=5)
imp.query("hang <= 5")[["target", "mat_hang", "hang", "mo_ta", "score_w_goc", "giam_score_w", "giam_R2_w",
                        "hang_nua_dau", "hang_nua_sau", "top5_ca_hai_nua"]].round(4)

# %%
imp_grp[["target", "mat_hang", "hang", "nhom_bien", "so_bien", "score_w_goc", "giam_score_w", "giam_R2_w"]].round(4)

# %%
print("Biến nằm trong top 5 ở cả hai nửa test:")
imp[imp.top5_ca_hai_nua][["target", "mat_hang", "mo_ta", "hang", "hang_nua_dau", "hang_nua_sau"]]

# %% [markdown]
# ## 7. Hình 20: biến quan trọng

# %%
fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
for r_i, target in enumerate(TARGETS):
    for c_i, crop in enumerate(CROPS):
        ax = axes[r_i, c_i]
        d = imp[(imp.target == TARGETS[target]) & (imp.mat_hang == CROPS[crop])].sort_values("hang", ascending=False)
        s0 = d["score_w_goc"].iloc[0]
        use = "giam_R2_w"
        colors = [COL[crop] if t else "#C9CED3" for t in d["top5_ca_hai_nua"]]
        ax.barh(d["mo_ta"], d[use], xerr=d[f"{use}_sd"], color=colors, error_kw={"elinewidth": 0.8, "ecolor": "#555"})
        ax.axvline(0, color="#333", lw=0.8)
        ax.set_xlabel("Mức giảm R²_w khi xáo trộn biến")
        ax.set_title(f"{CROPS[crop]} – target {TARGETS[target]} (Score_w gốc {s0:.3f})")
        ax.tick_params(axis="y", labelsize=8)
fig.suptitle("Hình 20. Permutation importance trên test của hồi quy có trọng số (30 lần xáo trộn mỗi biến)", y=1.0)
fig.text(0, -0.02, "Màu đậm: biến nằm trong top 5 ở cả hai nửa test; màu xám: không ổn định. Thanh sai số: ±1 độ lệch chuẩn "
         "qua 30 lần xáo trộn. " + pc.SOURCE_NOTE, fontsize=8)
fig.tight_layout()
pc.save_fig(fig, "H20_importance")
plt.show()

# %% [markdown]
# ## 8. So sánh với Bảng 7 (tương quan Spearman có ý nghĩa sau BH-FDR, notebook 03)

# %%
sp = pd.read_csv(pc.TAB / "03_hai_bien_weekly.csv")
sp = sp[sp["mau"] == "weekly_day_du"].assign(mat_hang=lambda d: d["dataset"].str.split("_").str[0].map(CROPS))
if len(sp):
    sig = sp[sp["co_y_nghia_FDR5"].astype(str) == "True"][["mat_hang", "X", "Y", "spearman_rho", "p_HAC_BH"]]
    sig = sig.assign(target=sig["Y"].map({"absr_pct": "|r|", "r_pct": "r"}))
    top3 = imp[imp.hang <= 3][["target", "mat_hang", "bien", "mo_ta", "hang"]]
    so_sanh = top3.merge(sig.rename(columns={"X": "bien"})[["target", "mat_hang", "bien", "spearman_rho", "p_HAC_BH"]],
                         on=["target", "mat_hang", "bien"], how="left")
    so_sanh["co_trong_bang_7"] = so_sanh["spearman_rho"].notna()
    display(so_sanh) if "display" in dir() else print(so_sanh)
    print("Các cặp có ý nghĩa trong Bảng 7:")
    print(sig.to_string(index=False))

# %% [markdown]
# ## 9. Trả lời câu hỏi
#
# Số liệu trích từ `09_score_w.csv`, `09_shrinkage.csv`, `09_importance.csv` (chạy với seed `pc.SEED`).
#
# **1. Vì sao với |r| không dùng mẫu số Σw·y²?**
# Mẫu số Σw·y² là sai số của dự báo "luôn bằng 0". Với r điều đó hợp lý: 0 là "không có ý kiến về hướng giá". Nhưng |r| luôn
# dương, trung bình train 3,33% (cà phê) và 2,95% (ngô), nên dự báo 0 là mốc quá dễ thắng. Chỉ cần đoán hằng số bằng
# trung bình train, Score_w với mẫu số Σw·y² đã đạt 0,748 (cà phê) và 0,706 (ngô) mà mô hình không học được gì. Thang đo
# khi đó đo "biết |r| dương" chứ không đo khả năng dự báo. Mẫu số Σw·(y − ȳ_train)² đặt mốc là đường trung bình, đúng như
# R² ngoài mẫu của notebook 07; vì vậy với w = 1 hai thang đo khớp nhau (kiểm tra ở mục 3).
#
# **2. Vì sao `w` không được tính từ `absr_pct`?**
# `absr_pct` là |r| của tuần **kế tiếp**, tức chính biến cần dự báo và là thông tin tương lai tại t. Nếu w lấy từ nó, thang đo
# sẽ "biết trước" tuần nào sẽ biến động mạnh, và nếu dùng để train thì mô hình học bằng đáp án (rò rỉ dữ liệu). Trọng số chính
# chỉ dùng tháng của tuần t và chế độ biến động tính từ `volatility_20d` đến t. Bản w = |r| thật chỉ dùng để chấm điểm
# (cột `score_w_theo_y`), như một kiểm tra độ nhạy: "mô hình có đúng ở những tuần thực sự biến động mạnh không".
#
# **3. Có trọng số rồi thì thứ hạng các mô hình có đổi không? Mô hình nào được lợi?**
# Với trọng số chính (w = 1/2/4), **thứ hạng không đổi** ở cả hai mặt hàng (xếp theo R²_w không cắt):
# ngô: shrinkage > hồi quy có trọng số > hồi quy tuyến tính > đường trung bình > LSTM có trọng số > LSTM > naive;
# cà phê: shrinkage > đường trung bình > hồi quy có trọng số > hồi quy tuyến tính > LSTM có trọng số > LSTM > naive.
# Nhưng **khoảng cách đổi**: hồi quy tuyến tính của ngô có R² 0,044 khi không trọng số, chỉ còn R²_w 0,004 (Score_w
# 0,209 → 0,061). Tức lợi thế của nó so với đường trung bình chủ yếu nằm ở các tuần bình thường, gần như mất ở các tuần
# rủi ro. Hồi quy train với `sqrt(w + 1)` được lợi (ngô R²_w 0,014, Score_w 0,119), shrinkage được lợi nhiều nhất (ngô Score_w
# 0,187; cà phê là mô hình duy nhất có Score_w > 0, bằng 0,113). Hai LSTM và naive vẫn kém đường trung bình.
# Với w = |r| thật, thứ hạng **có đổi**: hồi quy có trọng số lên đầu ở cả hai mặt hàng, hồi quy tuyến tính thứ 2, shrinkage
# xuống thứ 3; ở cà phê đường trung bình tụt từ hạng 2 xuống hạng 6 (sau cả hai LSTM). Mô hình dao động nhiều hơn (dự báo |r|
# cao hơn khi thị trường đang biến động) được lợi khi chấm theo đúng các tuần biến động mạnh.
#
# **4. Shrinkage làm Score_w tăng hay giảm? k được chọn bằng bao nhiêu?**
# **Tăng.** k chọn trên 15% cuối của train (122 tuần, từ 09/10/2017): **k = 0,7 cho cà phê, k = 0,8 cho ngô**. Trên test,
# Score_w của hồi quy có trọng số tăng từ 0 lên 0,113 (cà phê) và từ 0,119 lên 0,187 (ngô). Lý do giống bài Kaggle: dự báo
# kéo về trung bình bớt các tuần sai lớn, mà thang đo bình phương phạt nặng đúng các tuần đó. Shrinkage làm `score_w_theo_y`
# giảm nhẹ (cà phê 0,225 → 0,199; ngô 0,270 → 0,261) vì dự báo bị kéo phẳng ở chính các tuần biến động mạnh.
# Lưu ý: mọi mức cải thiện đều nhỏ (R²_w tốt nhất 0,035 ở ngô, 0,013 ở cà phê) và chưa có khoảng tin cậy; Score_w lấy căn nên
# phóng to các khác biệt nhỏ gần 0. Không nên trình bày là "dự báo tốt".
#
# **5. Top 3 biến quan trọng của mỗi mặt hàng là gì? Có khớp với Bảng 7 trong báo cáo không?**
# Target |r| (mô hình hồi quy có trọng số, xếp theo mức giảm R²_w):
# * **Ngô** (Score_w gốc 0,119): Z-score giá 1 năm (`px_z_1y`), số ngày Tmin ≤ 6°C (`frost_risk_days_30d`), số ngày
#   Tmax ≥ 32°C (`heat_days_30d`). Cả ba nằm trong top 5 ở cả hai nửa test. Xáo trộn một trong ba biến này làm Score_w về 0.
# * **Cà phê** (Score_w gốc = 0): lợi suất 2 tuần qua (`ret_2w`), `heat_days_30d`, dị thường cân bằng nước 90 ngày.
#   Chỉ `ret_2w` và `heat_days_30d` ổn định ở cả hai nửa.
#
# So với Bảng 7: **khớp một phần**. `px_z_1y` và `frost_risk_days_30d` của ngô, `ret_2w` của cà phê đều là cặp có ý nghĩa
# trong Bảng 7. Khác biệt:
# * `volatility_20d`, cặp mạnh nhất của ngô trong Bảng 7 (ρ = 0,24), chỉ xếp hạng 10 ở đây: tương quan Spearman của nó với
#   |r| giảm từ 0,27 ở train xuống 0,11 ở test, và nó tương quan với các biến thời tiết theo mùa.
# * `heat_days_30d` không có ý nghĩa trong Bảng 7 nhưng quan trọng trong mô hình nhiều biến; biến này tương quan
#   −0,57 với `frost_risk_days_30d` (cùng phản ánh mùa), nên tầm quan trọng của nó một phần là của cả cụm mùa vụ,
#   không phải tín hiệu riêng.
# * `px_z_1y` của cà phê có ý nghĩa trong Bảng 7 nhưng chỉ hạng 7.
#
# Target r: mọi mô hình đều kém dự báo 0 (Score_w = 0), nên importance chỉ cho biết mô hình **dựa vào** biến nào, không phải
# biến nào **dự báo được** hướng giá. Riêng ngô, `enso_oni` đứng đầu và ổn định ở hai nửa, khớp với cặp r duy nhất có ý nghĩa
# trong Bảng 7 (ENSO → r ngô, ρ = −0,12).
#
# **6. LSTM có trọng số có thắng đường trung bình không? So với hồi quy có trọng số thì sao?**
# **Không thắng.** Nhân sai số với `sqrt(w + 1)` trong loss làm LSTM nhích lên một chút nhưng vẫn kém đường trung bình ở
# mọi cách chấm: R²_w −0,056 (cà phê, LSTM thường −0,057) và −0,073 (ngô, LSTM thường −0,101); Score_w = 0 ở cả hai mặt hàng.
# So với **hồi quy có trọng số** thì kém rõ: R²_w của hồi quy có trọng số là −0,001 (cà phê) và +0,014 (ngô); MAE của LSTM
# có trọng số 2,571 / 1,764 so với 2,518 / 1,674. Chỉ khi chấm theo |r| thật, LSTM có trọng số của cà phê mới hơn đường trung
# bình (R²_w theo y 0,015) nhưng vẫn thua hồi quy có trọng số (0,051). Với ~700 tuần train, LSTM 16 đơn vị không học thêm được
# gì mà hồi quy tuyến tính chưa có; trọng số không thay đổi kết luận của notebook 07.
