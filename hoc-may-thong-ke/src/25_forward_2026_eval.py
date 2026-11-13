"""
25_forward_2026_eval.py — Forward test 01–10/2026
==================================================
Dữ liệu từ config date_range.forward_test_start (2026-01-01) chưa từng được dùng khi thiết kế pipeline
(feature, tham số, threshold đều chốt trên dữ liệu ≤ 2025). Nó nằm ở cuối tập test 70/10/20 nên mô hình
không tune tham số/threshold trên nó. Riêng LightGBM daily dùng walk-forward: từng cửa sổ có thể train
trên phần 2026 đã qua, với embargo ở cả biên validation nội bộ và test; đây không phải frozen holdout.
Script tách phần 2026 trong test_predictions của từng mô hình binary và so với
phần test trước 2026:

  - AUC + khoảng tin cậy 95% (block bootstrap — nhãn daily chồng lấn 7 phiên nên không lấy mẫu từng dòng)
  - F1 / precision / recall với threshold đã tune trên val (results JSON) — KHÔNG tune lại
  - Backtest long-only không chồng lấn (daily lấy mỗi 7 phiên): lợi nhuận chiến lược vs buy & hold

Output: models/25_forward_2026/forward_2026_results.csv

Chạy:
    python hoc-may-thong-ke/src/25_forward_2026_eval.py
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "src"))  # paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py

INTEGRATED_DIR = os.path.join(paths.PROCESSED)
TENSOR_DIR     = os.path.join(paths.TENSORS_BINARY)
OUTPUT_DIR     = os.path.join(paths.MODELS, "25_forward_2026")
os.makedirs(OUTPUT_DIR, exist_ok=True)
import expiry_policy   # eval_exclude: AUC/F1 chỉ trên dòng đã lọc; backtest đứng ngoài ở dòng eval_exclude

with open(os.path.join(paths.CONFIG, "coordinates.json")) as _f:
    FORWARD_START = pd.Timestamp(json.load(_f)["date_range"]["forward_test_start"], tz="UTC")

TAGS = [
    "integrated_coffee_daily",
    "integrated_coffee_weekly",
    "integrated_corn_daily",
    "integrated_corn_weekly",
]

# model_key -> (thư mục, cột xác suất, file có cột Date hay không)
MODELS = {
    "lgbm":  ("14_lgbm_baseline",     "y_prob_lgb",   True),
    "rf":    ("15_rf_baseline",       "y_prob_rf",    True),
    "lstm":  ("16_lstm_hybrid",       "y_prob_lstm",  False),
    "tcn":   ("17_tcn_hybrid",        "y_prob_tcn",   False),
    "stack": ("18_stacking_ensemble", "y_prob_stack", True),
}

N_BOOT = 2000
BLOCK_ROWS = {"daily": 20, "weekly": 4}   # ~1 tháng mỗi khối


# ─── Loading ──────────────────────────────────────────────────────────────────

def load_predictions(tag: str, model_key: str) -> tuple[pd.DataFrame, float] | None:
    """Test predictions [Date, y_true, prob] + threshold đã tune trên val."""
    sub, prob_col, has_date = MODELS[model_key]
    pred_path   = os.path.join(paths.MODELS, sub, f"test_predictions_{tag}.csv")
    result_path = os.path.join(paths.MODELS, sub, f"results_{tag}.json")
    if not (os.path.exists(pred_path) and os.path.exists(result_path)):
        return None

    with open(result_path) as f:
        results = json.load(f)
    pred = pd.read_csv(pred_path)

    if has_date:
        pred["Date"] = pd.to_datetime(pred["Date"], utc=True)
    else:
        # LSTM/TCN không lưu Date — lấy từ test_metadata của cửa sổ tốt nhất (giống 18_stacking_ensemble.py)
        meta_path = os.path.join(TENSOR_DIR, f"win_{results.get('best_window')}", tag, "test_metadata.parquet")
        if not os.path.exists(meta_path):
            return None
        dates = pd.to_datetime(pd.read_parquet(meta_path)["Date"].values, utc=True)
        n = min(len(pred), len(dates))
        pred = pred.iloc[-n:].reset_index(drop=True)
        pred["Date"] = dates[-n:]

    pred = pred.rename(columns={prob_col: "prob"})[["Date", "y_true", "prob"]]
    return pred, float(results.get("best_threshold", 0.5))


def load_returns(tag: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(INTEGRATED_DIR, f"{tag}.csv"), usecols=["Date", "return_future", "eval_exclude"])
    df["Date"] = pd.to_datetime(df["Date"], utc=True)
    df["keep"] = expiry_policy.eval_keep(df)
    return df[["Date", "return_future", "keep"]].dropna()


# ─── Metrics ──────────────────────────────────────────────────────────────────

def block_bootstrap_auc(y: np.ndarray, p: np.ndarray, block: int, seed: int = 42) -> tuple[float, float]:
    """95% CI của AUC bằng circular block bootstrap (giữ tương quan chuỗi trong mỗi khối)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    n_blocks = int(np.ceil(n / block))
    aucs = []
    for _ in range(N_BOOT):
        starts = rng.integers(0, n, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    if len(aucs) < 100:
        return float("nan"), float("nan")
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def evaluate_slice(sl_all: pd.DataFrame, thr: float, is_daily: bool) -> dict:
    # Vùng sắp đáo hạn: AUC/CI/F1 chỉ trên dòng không eval_exclude. Backtest lấy mẫu không chồng lấn trên chuỗi
    # đầy đủ như cũ và đứng ngoài thị trường ở dòng eval_exclude (cả chiến lược lẫn buy & hold), giống 19.
    sl = sl_all[sl_all["keep"]].reset_index(drop=True)
    y, p = sl["y_true"].values.astype(int), sl["prob"].values
    pred = (p >= thr).astype(int)
    two_classes = len(np.unique(y)) > 1
    auc = roc_auc_score(y, p) if two_classes else float("nan")
    lo, hi = (block_bootstrap_auc(y, p, BLOCK_ROWS["daily" if is_daily else "weekly"])
              if two_classes else (float("nan"), float("nan")))

    # Backtest không chồng lấn: return_future là return 7 phiên (daily) / 1 tuần (weekly)
    bt = sl_all.dropna(subset=["return_future"])
    bt = bt.iloc[::7] if is_daily else bt
    keep_bt = bt["keep"].values.astype(bool)
    sig = ((bt["prob"].values >= thr) & keep_bt).astype(int)
    ret = bt["return_future"].values
    strat = float(np.prod(1 + np.where(sig == 1, ret, 0.0)) - 1)
    bh = float(np.prod(1 + np.where(keep_bt, ret, 0.0)) - 1)

    return {
        "n": len(sl), "n_all": len(sl_all), "base_rate": float(y.mean()),
        "auc": auc, "auc_ci_lo": lo, "auc_ci_hi": hi,
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "pred_pos_rate": float(pred.mean()),
        "bt_periods": len(bt), "bt_trade_rate": float(sig.mean()) if len(sig) else float("nan"),
        "strategy_return": strat, "bh_return": bh, "excess_return": strat - bh,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print(f"Forward test: các dòng test từ {FORWARD_START:%Y-%m-%d} so với phần test trước đó")
    rows = []
    for tag in TAGS:
        is_daily = "daily" in tag
        returns = load_returns(tag)
        for model_key in MODELS:
            loaded = load_predictions(tag, model_key)
            if loaded is None:
                print(f"   [MISS] {tag} / {model_key}")
                continue
            pred, thr = loaded
            pred = pred.merge(returns, on="Date", how="left")
            pred["keep"] = pred["keep"].fillna(False).astype(bool)
            for period, sl in [("test_pre_2026", pred[pred["Date"] < FORWARD_START]),
                               ("forward_2026", pred[pred["Date"] >= FORWARD_START])]:
                if len(sl) < 10:
                    continue
                rows.append({"tag": tag, "model": model_key, "period": period, "threshold": thr,
                             "date_min": f"{sl['Date'].min():%Y-%m-%d}", "date_max": f"{sl['Date'].max():%Y-%m-%d}",
                             **evaluate_slice(sl.reset_index(drop=True), thr, is_daily)})

    df = pd.DataFrame(rows)
    if df.empty:
        print("[ERROR] Không có predictions — chạy 14–18 trước.")
        return
    out_path = os.path.join(OUTPUT_DIR, "forward_2026_results.csv")
    df.to_csv(out_path, index=False)

    print(f"\n{'═' * 108}")
    print("  FORWARD TEST 2026 vs TEST TRƯỚC 2026 (threshold tune trên val, không tune lại)")
    print(f"{'═' * 108}")
    print(f"  {'Dataset':<15} {'Model':<6} {'Period':<14} {'n':>5} {'Base':>6} {'AUC':>6} {'95% CI':>15}"
          f" {'F1':>6} {'Strat':>8} {'B&H':>8} {'Excess':>8}")
    for _, r in df.iterrows():
        ci = f"[{r['auc_ci_lo']:.2f}, {r['auc_ci_hi']:.2f}]" if not np.isnan(r["auc_ci_lo"]) else "-"
        print(f"  {r['tag'].replace('integrated_', ''):<15} {r['model']:<6} {r['period']:<14} {r['n']:>5}"
              f" {r['base_rate']:>6.3f} {r['auc']:>6.3f} {ci:>15} {r['f1']:>6.3f}"
              f" {r['strategy_return']:>+8.1%} {r['bh_return']:>+8.1%} {r['excess_return']:>+8.1%}")
    fwd = df[df["period"] == "forward_2026"]
    n_sig = int((fwd["auc_ci_lo"] > 0.5).sum())
    print(f"\n  {n_sig}/{len(fwd)} cặp (dataset, model) có AUC 2026 với cận dưới CI > 0.5")
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
