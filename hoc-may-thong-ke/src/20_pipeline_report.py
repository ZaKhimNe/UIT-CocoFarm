"""
pipeline_report_v2.py — Sprint 6: Tự động sinh PIPELINE_REPORT_v2.md
=====================================================================
Đọc results JSON + val/test CSV từ tất cả models, tổng hợp thành báo cáo markdown.

Chạy sau khi tất cả models đã hoàn thành:
    python hoc-may-thong-ke/src/20_pipeline_report.py   # → dataset/docs/PIPELINE_REPORT_v2.md
"""

import os
import sys
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "src"))  # paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py
import expiry_policy   # val/test: chỉ dòng ngoài vùng hợp đồng sắp đáo hạn

MODEL_DIRS = {
    "lgbm":  os.path.join(paths.MODELS, "14_lgbm_baseline"),
    "lstm":  os.path.join(paths.MODELS, "16_lstm_hybrid"),
    "tcn":   os.path.join(paths.MODELS, "17_tcn_hybrid"),
    "rf":    os.path.join(paths.MODELS, "15_rf_baseline"),
    "stack": os.path.join(paths.MODELS, "18_stacking_ensemble"),
}
INTEGRATED_DIR  = os.path.join(paths.PROCESSED)
BACKTEST_DIR    = os.path.join(paths.ARCHIVE_BACKTEST_MODELS, "19_backtesting")
OUTPUT_PATH     = os.path.join(paths.DOCS, "PIPELINE_REPORT_v2.md")

TAGS = [
    "integrated_coffee_daily",
    "integrated_coffee_weekly",
    "integrated_corn_daily",
    "integrated_corn_weekly",
]

DISPLAY_NAMES = {
    "integrated_coffee_daily":   "Coffee Daily",
    "integrated_coffee_weekly":  "Coffee Weekly",
    "integrated_corn_daily":     "Corn Daily",
    "integrated_corn_weekly":    "Corn Weekly",
}


# ─── Loaders ──────────────────────────────────────────────────────────────────

def load_results(tag: str, model_key: str) -> dict:
    path = os.path.join(MODEL_DIRS[model_key], f"results_{tag}.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def load_split_metrics(tag: str, model_key: str, split: str) -> dict:
    """Extract metrics for a specific split from results JSON."""
    data = load_results(tag, model_key)
    splits = data.get("splits", {})
    return splits.get(split, {})


def load_backtest(tag: str) -> pd.DataFrame | None:
    path = os.path.join(BACKTEST_DIR, f"backtest_results_{tag}.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def load_integrated_stats(tag: str) -> dict:
    """Tính base rate và positive distribution từ integrated CSV."""
    path = os.path.join(INTEGRATED_DIR, f"{tag}.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    n  = len(df)
    target_col = "target_binary" if "target_binary" in df.columns else "target"
    if target_col not in df.columns:
        return {"n_total": n}

    # Phân chia theo cùng logic 70/10/20
    horizon    = 7 if "daily" in tag else 1
    val_start  = int(n * 0.7)
    test_start = int(n * 0.8)
    train_df = df.iloc[: val_start  - horizon]
    val_df   = df.iloc[  val_start  : test_start - horizon]
    test_df  = df.iloc[  test_start :]

    def stats(split_df):
        if split_df.empty or target_col not in split_df.columns:
            return {"n": 0, "n_pos": 0, "base_rate": float("nan")}
        tgt = split_df[target_col].dropna()
        return {
            "n":         len(tgt),
            "n_pos":     int(tgt.sum()),
            "base_rate": round(float(tgt.mean()), 4),
        }

    # Val/test: sau khi bỏ dòng eval_exclude (vùng hợp đồng sắp đáo hạn); train giữ mọi dòng
    return {
        "n_total":  n,
        "train":    stats(train_df),
        "val":      stats(expiry_policy.filter_eval(val_df)),
        "test":     stats(expiry_policy.filter_eval(test_df)),
        "val_all":  len(val_df),
        "test_all": len(test_df),
    }


# ─── Formatting ───────────────────────────────────────────────────────────────

def _v(x, fmt=".4f") -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return format(x, fmt)


def _pct(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:+.1%}"


def _flag(v, warn_below=None, ok_above=None) -> str:
    """Thêm ⚠️ hoặc ✅ dựa trên ngưỡng."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return " ❓"
    if warn_below is not None and v < warn_below:
        return " ⚠️"
    if ok_above is not None and v >= ok_above:
        return " ✅"
    return ""


# ─── Report sections ──────────────────────────────────────────────────────────

def section_header(lines: list) -> None:
    today = datetime.now().strftime("%Y-%m-%d")
    lines += [
        "# Báo Cáo Kết Quả Pipeline v2 — DS108",
        f"**Ngày chạy:** {today}  ",
        "**Dữ liệu:** Coffee (KC=F) & Corn (ZC=F) — Binary classification v2, 04/2004–10/2026  ",
        "**Target:** return 7 phiên (daily) / 1 tuần (weekly) của giá USD đã khử roll (`Close_rolladj`) "
        "> 2.5% (corn weekly 1.5%)  ",
        "**Feature:** mức giá không dừng bị loại khỏi đầu vào mô hình (`dataset/src/integration/feature_policy.py`)  ",
        "**Đánh giá:** val/test bỏ các nhãn có khoảng [t, t+h] chạm vùng hợp đồng sắp đáo hạn "
        "(N phiên trước LTD + LTD + phiên sau; cà phê N=20, ngô N=10 — `dataset/src/integration/expiry_policy.py`); train giữ mọi dòng. "
        "Backtest đứng ngoài thị trường ở các kỳ đó (cả buy & hold).",
        "",
        "---",
        "",
    ]


def section_data(lines: list) -> None:
    lines += [
        "## 1. Dữ Liệu & Phân Chia",
        "",
        "| Dataset | Total | Train | Val (lọc/tổng) | Test (lọc/tổng) | Base (Train) | Base (Val) | Base (Test) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for tag in TAGS:
        s = load_integrated_stats(tag)
        if not s:
            continue
        name  = DISPLAY_NAMES.get(tag, tag)
        tr    = s.get("train", {})
        vl    = s.get("val",   {})
        te    = s.get("test",  {})
        flag  = " ⚠️" if (te.get("n_pos", 1) == 0) else ""
        lines.append(
            f"| {name} | {s.get('n_total', '?')} | {tr.get('n','?')} | {vl.get('n','?')}/{s.get('val_all','?')} "
            f"| {te.get('n','?')}/{s.get('test_all','?')} | {_v(tr.get('base_rate'), '.1%')} "
            f"| {_v(vl.get('base_rate'), '.1%')} | **{_v(te.get('base_rate'), '.1%')}**{flag} |"
        )
    lines += ["", "---", ""]


def section_model_results(lines: list) -> None:
    lines += [
        "## 2. Kết Quả Mô Hình",
        "",
    ]
    model_keys = ["lgbm", "lstm", "tcn", "rf", "stack"]
    model_names = {"lgbm": "LightGBM", "lstm": "LSTM", "tcn": "TCN", "rf": "RF", "stack": "Stacking"}

    for tag in TAGS:
        name = DISPLAY_NAMES.get(tag, tag)
        lines += [f"### {name}", ""]
        lines += [
            "| Model | Train AUC | Val AUC | Test AUC | Test PR-AUC | Test F1 |",
            "|---|---|---|---|---|---|",
        ]
        for mk in model_keys:
            tr  = load_split_metrics(tag, mk, "train")
            vl  = load_split_metrics(tag, mk, "val")
            te  = load_split_metrics(tag, mk, "test")
            if not te:
                continue
            tr_auc = tr.get("auc_roc")
            vl_auc = vl.get("auc_roc")
            te_auc = te.get("auc_roc")
            gap    = (tr_auc - vl_auc) if (tr_auc and vl_auc) else None
            gap_flag = f" (gap={gap:.2f}⚠️)" if (gap and gap > 0.15) else ""
            lines.append(
                f"| {model_names[mk]} | {_v(tr_auc)}{gap_flag} | {_v(vl_auc)} "
                f"| **{_v(te_auc)}** | {_v(te.get('pr_auc'))} | {_v(te.get('f1'))} |"
            )
        lines += [""]

    lines += ["---", ""]


def section_backtesting(lines: list) -> None:
    lines += [
        "## 3. Backtesting",
        "",
    ]
    all_bt = []
    for tag in TAGS:
        df = load_backtest(tag)
        if df is not None and not df.empty:
            all_bt.append(df)

    if not all_bt:
        lines += ["*Chưa có dữ liệu backtesting — chạy backtesting_engine.py trước.*", "", "---", ""]
        return

    combined = pd.concat(all_bt, ignore_index=True)
    lines += [
        "| Dataset | Model | Sharpe | MDD | Win Rate | Return | BH Return |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in combined.iterrows():
        tag  = row.get("tag", "")
        name = DISPLAY_NAMES.get(tag, tag.replace("integrated_", ""))
        lines.append(
            f"| {name} | {row.get('model','?')} "
            f"| {_v(row.get('sharpe'), '.3f')} "
            f"| {_v(row.get('max_drawdown'), '.3f')} "
            f"| {_v(row.get('win_rate'), '.3f')} "
            f"| {_pct(row.get('total_return'))} "
            f"| {_pct(row.get('bh_total_return'))} |"
        )

    lines += ["", "---", ""]


def section_diagnosis(lines: list) -> None:
    lines += [
        "## 4. Chẩn đoán & Cảnh báo",
        "",
    ]
    issues = []
    for tag in TAGS:
        s = load_integrated_stats(tag)
        te = s.get("test", {})
        if te.get("n_pos", 1) == 0:
            issues.append(f"- **{DISPLAY_NAMES.get(tag, tag)}**: 0 positives trong test set → AUC = NaN")

        for mk in ["lgbm", "lstm", "tcn", "rf"]:
            tr = load_split_metrics(tag, mk, "train")
            vl = load_split_metrics(tag, mk, "val")
            tr_auc = tr.get("auc_roc")
            vl_auc = vl.get("auc_roc")
            if tr_auc and vl_auc and (tr_auc - vl_auc) > 0.15:
                issues.append(
                    f"- **{DISPLAY_NAMES.get(tag, tag)} / {mk.upper()}**: "
                    f"Overfit gap = {tr_auc - vl_auc:.3f} (train={tr_auc:.3f}, val={vl_auc:.3f})"
                )

    if not issues:
        lines += ["Không phát hiện vấn đề nghiêm trọng."]
    else:
        lines += issues

    lines += ["", "---", ""]


def section_conclusion(lines: list) -> None:
    lines += [
        "## 5. Kết Luận",
        "",
        "*(Cập nhật thủ công sau khi xem xét kết quả backtesting)*",
        "",
        "| Metric | Khuyến nghị |",
        "|--------|-------------|",
        "| Target mode tốt nhất | TBD — so sánh Sharpe: binary vs soft vs regression |",
        "| Model tốt nhất | TBD — xem Test AUC + Sharpe |",
        "| Corn Weekly | Threshold 1.5% → kiểm tra base rate val/test > 5% |",
        "",
    ]


def section_forward_2026(lines: list) -> None:
    """Phần test từ 2026-01-01 (dữ liệu chưa dùng khi thiết kế pipeline) — từ 25_forward_2026_eval.py."""
    path = os.path.join(paths.MODELS, "25_forward_2026", "forward_2026_results.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    lines += [
        "## 6. Forward Test 2026",
        "",
        "Threshold tune trên val, không tune lại. CI 95% của AUC: block bootstrap (khối ~1 tháng).",
        "LightGBM daily dùng walk-forward: có thể cập nhật bằng các dòng 2026 đã qua, với embargo. "
        "Forward 2026 của mô hình này không phải holdout với mô hình cố định.",
        "",
        "| Dataset | Model | Giai đoạn | n | Base | AUC | 95% CI | Strategy | B&H |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['tag'].replace('integrated_', '').replace('_', ' ').title()} | {r['model']} | {r['period']}"
            f" | {r['n']} | {r['base_rate']:.1%} | {_v(r['auc'], '.3f')}"
            f" | [{_v(r['auc_ci_lo'], '.2f')}, {_v(r['auc_ci_hi'], '.2f')}]"
            f" | {r['strategy_return']:+.1%} | {r['bh_return']:+.1%} |"
        )
    fwd = df[df["period"] == "forward_2026"]
    lines += ["", f"**{int((fwd['auc_ci_lo'] > 0.5).sum())}/{len(fwd)}** cặp (dataset, model) có cận dưới CI "
                  "của AUC 2026 > 0.5.", ""]


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    lines: list[str] = []

    section_header(lines)
    section_data(lines)
    section_model_results(lines)
    section_backtesting(lines)
    section_diagnosis(lines)
    section_conclusion(lines)
    section_forward_2026(lines)

    report = "\n".join(lines)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"[V] Báo cáo đã lưu: {OUTPUT_PATH}")
    print(f"    Sections: header, data, model_results, backtesting, diagnosis, conclusion, forward_2026")


if __name__ == "__main__":
    main()
