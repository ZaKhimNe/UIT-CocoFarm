"""
00_sanity_checks.py — DS108 Pipeline Sanity Checks

Chạy 8 kiểm tra tính toàn vẹn dữ liệu tự động. In PASS/FAIL cho từng check.
Exit code 0 nếu tất cả PASS, exit code 1 nếu có bất kỳ FAIL nào (CI/CD friendly).

Chạy:
    python dataset/src/validation/00_sanity_checks.py
"""

import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py
from feature_policy import is_excluded   # target theo tiền tố + mức giá không dừng
import expiry_policy                     # vùng sắp đáo hạn: eval_exclude / sessions_to_expiry

# ─── Paths ────────────────────────────────────────────────────────────────────

INTEGRATED_DIR = os.path.join(paths.PROCESSED)
TENSOR_DIR     = os.path.join(paths.TENSORS_BINARY)

INTEGRATED_FILES = [
    "integrated_coffee_daily.csv",
    "integrated_coffee_weekly.csv",
    "integrated_corn_daily.csv",
    "integrated_corn_weekly.csv",
]

SPLIT_TRAIN = 0.70
SPLIT_VAL   = 0.80

# ─── Helpers ──────────────────────────────────────────────────────────────────

_n_pass = 0
_n_fail = 0
_n_warn = 0


def _ok(msg: str) -> None:
    print(f"  [PASS] {msg}")
    global _n_pass
    _n_pass += 1


def _fail(msg: str) -> None:
    print(f"  [FAIL] {msg}")
    global _n_fail
    _n_fail += 1


def _warn(msg: str) -> None:
    print(f"  [WARN] {msg}")
    global _n_warn
    _n_warn += 1


def _load_integrated(fname: str) -> pd.DataFrame | None:
    fpath = os.path.join(INTEGRATED_DIR, fname)
    if not os.path.exists(fpath):
        _warn(f"{fname} not found — skipped")
        return None
    df = pd.read_csv(fpath, parse_dates=["Date"])
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    return df


def _tensor_folders() -> list[str]:
    """Return all leaf tensor dataset folders."""
    folders = []
    if not os.path.isdir(TENSOR_DIR):
        return folders
    for win_dir in sorted(os.listdir(TENSOR_DIR)):
        win_path = os.path.join(TENSOR_DIR, win_dir)
        if not os.path.isdir(win_path) or not win_dir.startswith("win_"):
            continue
        for ds_dir in sorted(os.listdir(win_path)):
            ds_path = os.path.join(win_path, ds_dir)
            if os.path.isdir(ds_path):
                folders.append(ds_path)
    return folders


# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 1 — Integrated data: no NaN
# ═══════════════════════════════════════════════════════════════════════════════
def check_1_no_nan() -> None:
    print("\n[CHECK 1] Integrated data — no NaN after preprocessing")
    for fname in INTEGRATED_FILES:
        df = _load_integrated(fname)
        if df is None:
            continue
        nan_count = df.isna().sum().sum()
        if nan_count == 0:
            _ok(f"{fname} ({len(df)} rows, 0 NaN)")
        else:
            _fail(f"{fname} has {nan_count} NaN values")


# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 2 — Train/Val/Test split: zero date overlap
# ═══════════════════════════════════════════════════════════════════════════════
def check_2_no_overlap() -> None:
    print("\n[CHECK 2] Train/Val/Test split — zero date overlap")
    for fname in INTEGRATED_FILES:
        df = _load_integrated(fname)
        if df is None:
            continue
        n       = len(df)
        horizon = 7 if "daily" in fname else 1
        val_start  = int(n * SPLIT_TRAIN)
        test_start = int(n * SPLIT_VAL)
        train_end  = val_start - horizon
        val_end    = test_start - horizon

        train_dates = set(df["Date"].iloc[:train_end].astype(str))
        val_dates   = set(df["Date"].iloc[val_start:val_end].astype(str))
        test_dates  = set(df["Date"].iloc[test_start:].astype(str))

        tv = len(train_dates & val_dates)
        vt = len(val_dates & test_dates)
        tt = len(train_dates & test_dates)

        if tv == 0 and vt == 0 and tt == 0:
            _ok(f"{fname}  train-val={tv}, val-test={vt}, train-test={tt} overlap")
        else:
            _fail(f"{fname}  overlap: train-val={tv}, val-test={vt}, train-test={tt}")


# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 3 — Target cols not in feature tensor X_train
# ═══════════════════════════════════════════════════════════════════════════════
def check_3_no_target_leak() -> None:
    print("\n[CHECK 3] Target / price-level columns not in feature tensor X_train")
    folders = _tensor_folders()
    if not folders:
        _warn("No tensor folders found in tensors/binary/ — skipped")
        return

    for folder in folders:
        tag = os.path.relpath(folder, TENSOR_DIR)
        meta_path = os.path.join(folder, "train_metadata.parquet")
        x_path    = os.path.join(folder, "X_train_dynamic.npy")

        if not os.path.exists(meta_path) or not os.path.exists(x_path):
            _warn(f"{tag} — missing metadata or tensor, skipped")
            continue

        # metadata = các cột feature đã qua chọn lọc + các cột bị loại (Date, target, mức giá).
        # Số chiều X (động + tĩnh) phải đúng bằng số cột KHÔNG bị loại -> không cột target/mức giá nào lọt vào X
        meta = pd.read_parquet(meta_path)
        feature_cols = [c for c in meta.columns if not is_excluded(c)]
        static_path = os.path.join(folder, "X_train_static.npy")
        n_static = np.load(static_path).shape[1] if os.path.exists(static_path) else 0
        actual_d = np.load(x_path).shape[2] + n_static

        if actual_d == len(feature_cols):
            _ok(f"{tag} — 0 target/level cols in X, D={actual_d} (dynamic+static)")
        else:
            _fail(f"{tag} — X has D={actual_d} but metadata has {len(feature_cols)} allowed feature cols")


# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 4 — Shape consistency X and y
# ═══════════════════════════════════════════════════════════════════════════════
def check_4_shape_consistency() -> None:
    print("\n[CHECK 4] Tensor shape consistency — X and y same N")
    folders = _tensor_folders()
    if not folders:
        _warn("No tensor folders found — skipped")
        return

    for folder in folders:
        tag = os.path.relpath(folder, TENSOR_DIR)
        ok_all = True
        for split in ("train", "val", "test"):
            x_dyn  = os.path.join(folder, f"X_{split}_dynamic.npy")
            x_stat = os.path.join(folder, f"X_{split}_static.npy")
            y_file = os.path.join(folder, f"y_{split}.npy")

            if not os.path.exists(x_dyn) or not os.path.exists(y_file):
                _warn(f"{tag}/{split} — missing file, skipped")
                ok_all = False
                continue

            X_dyn = np.load(x_dyn)
            y     = np.load(y_file)

            if X_dyn.shape[0] != y.shape[0]:
                _fail(f"{tag}/{split} X_dyn N={X_dyn.shape[0]} != y N={y.shape[0]}")
                ok_all = False

            if os.path.exists(x_stat):
                X_stat = np.load(x_stat)
                if X_stat.shape[0] != y.shape[0]:
                    _fail(f"{tag}/{split} X_stat N={X_stat.shape[0]} != y N={y.shape[0]}")
                    ok_all = False

        if ok_all:
            _ok(f"{tag} — all splits consistent")


# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 5 — X_train in [0, 1] (MinMaxScaler fit on train only)
# ═══════════════════════════════════════════════════════════════════════════════
def check_5_scaler_range() -> None:
    print("\n[CHECK 5] Scaler range — X_train in [0, 1]; X_test may exceed (WARN only)")
    folders = _tensor_folders()
    if not folders:
        _warn("No tensor folders found — skipped")
        return

    for folder in folders:
        tag = os.path.relpath(folder, TENSOR_DIR)
        x_train_path = os.path.join(folder, "X_train_dynamic.npy")
        x_test_path  = os.path.join(folder, "X_test_dynamic.npy")

        if not os.path.exists(x_train_path):
            _warn(f"{tag} — X_train_dynamic.npy not found, skipped")
            continue

        X_train = np.load(x_train_path)
        t_min = float(X_train.min())
        t_max = float(X_train.max())

        if t_min >= -1e-6 and t_max <= 1 + 1e-6:
            _ok(f"{tag} X_train in [{t_min:.4f}, {t_max:.4f}]")
        else:
            _fail(f"{tag} X_train out of [0,1]: min={t_min:.4f}, max={t_max:.4f}")

        if os.path.exists(x_test_path):
            X_test  = np.load(x_test_path)
            n_out   = int(np.sum((X_test < 0) | (X_test > 1)))
            if n_out > 0:
                _warn(f"{tag} X_test has {n_out} values outside [0,1] — expected (unseen extremes)")
            else:
                _ok(f"{tag} X_test all within [0,1]")


# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 6 — Base rate sanity (10% – 60%)
# ═══════════════════════════════════════════════════════════════════════════════
def check_6_base_rate() -> None:
    print("\n[CHECK 6] Base rate sanity — y_train in [10%, 60%]")
    folders = _tensor_folders()
    if not folders:
        _warn("No tensor folders found — skipped")
        return

    for folder in folders:
        tag = os.path.relpath(folder, TENSOR_DIR)
        y_path = os.path.join(folder, "y_train.npy")
        if not os.path.exists(y_path):
            _warn(f"{tag} — y_train.npy not found, skipped")
            continue

        y_train = np.load(y_path)
        # Skip multiclass tensors (values not in {0,1})
        unique_vals = np.unique(y_train)
        if not set(unique_vals).issubset({0, 1, 0.0, 1.0}):
            _ok(f"{tag} — multiclass target, base rate check skipped")
            continue

        base_rate = float(y_train.mean())
        if 0.10 <= base_rate <= 0.60:
            _ok(f"{tag} base_rate={base_rate:.1%}")
        else:
            _fail(f"{tag} base_rate={base_rate:.1%} outside [10%, 60%]")


# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 7 — Date monotonicity
# ═══════════════════════════════════════════════════════════════════════════════
def check_7_date_monotonic() -> None:
    print("\n[CHECK 7] Date monotonicity — dates strictly increasing")
    for fname in INTEGRATED_FILES:
        df = _load_integrated(fname)
        if df is None:
            continue
        dates = df["Date"].values
        if (dates[1:] > dates[:-1]).all():
            _ok(f"{fname} — dates strictly increasing")
        else:
            n_bad = int((dates[1:] <= dates[:-1]).sum())
            _fail(f"{fname} — {n_bad} non-increasing date steps")


# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 8 — return_future uses shift(-horizon), not shift(+horizon)
# ═══════════════════════════════════════════════════════════════════════════════
def check_8_return_future_direction() -> None:
    print("\n[CHECK 8] return_future direction — recomputed from Close_rolladj.shift(-horizon) (corr > 0.999)")
    for fname in INTEGRATED_FILES:
        df = _load_integrated(fname)
        if df is None:
            continue
        if "return_future" not in df.columns or "Close_rolladj" not in df.columns:
            _warn(f"{fname} — missing return_future or Close_rolladj, skipped")
            continue

        horizon = 7 if "daily" in fname else 1
        recalc  = df["Close_rolladj"].shift(-horizon) / df["Close_rolladj"] - 1
        mask    = df["return_future"].notna() & recalc.notna()

        corr = df.loc[mask, "return_future"].corr(recalc[mask])
        # return_future được tính trên chuỗi liên tục TRƯỚC dropna(); dataset gần như không còn lỗ hổng
        # giữa chuỗi nên tính lại trên CSV phải khớp gần tuyệt đối — shift sai chiều cho corr ~ 0
        if corr > 0.999:
            _ok(f"{fname} return_future correctly computed (corr={corr:.4f})")
        else:
            _fail(f"{fname} return_future correlation={corr:.4f} — possible look-ahead!")


# ═══════════════════════════════════════════════════════════════════════════════
# CHECK 9–11 — Vùng hợp đồng sắp đáo hạn (dataset/src/integration/expiry_policy.py)
# ═══════════════════════════════════════════════════════════════════════════════
MODELS_DIR    = str(paths.MODELS)
TENSOR_DIRS   = {"binary": paths.TENSORS_BINARY, "multiclass_soft": paths.TENSORS_MC, "regression": paths.TENSORS_REG}
TABULAR_DIRS  = ["14_lgbm_baseline", "14b_lgbm_multiclass", "14c_lgbm_regression",
                 "15_rf_baseline", "15b_rf_multiclass", "15c_rf_regression", "22_hurdle_model"]
SEQ_DIRS      = {"16_lstm_hybrid": "binary", "17_tcn_hybrid": "binary",
                 "16b_lstm_multiclass": "multiclass_soft", "17b_tcn_multiclass": "multiclass_soft",
                 "16c_lstm_regression": "regression", "17c_tcn_regression": "regression"}


def _split_eval_counts(df: pd.DataFrame, fname: str) -> dict:
    """Số dòng val/test trước và sau khi bỏ eval_exclude, với đúng ranh giới chia của 13/14."""
    n = len(df)
    horizon = 7 if "daily" in fname else 1
    val_start, test_start = int(n * SPLIT_TRAIN), int(n * SPLIT_VAL)
    keep = expiry_policy.eval_keep(df)
    return {"val_total": test_start - horizon - val_start, "val_kept": int(keep[val_start:test_start - horizon].sum()),
            "test_total": n - test_start, "test_kept": int(keep[test_start:].sum())}


CONTENT_LEDGER = paths.DATA / "processed_content.json"   # {file: {"sha256", "since", "source"}} — 00 tự cập nhật
_CONTENT_SINCE: dict | None = None


def _sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _content_since() -> dict:
    """Thời điểm sớm nhất đã biết mà NỘI DUNG hiện tại (SHA-256) của từng file processed đã tồn tại.
    Bước 11 ghi lại file y hệt (cùng hash) chỉ làm mới mtime, không làm mới thời điểm này; nội dung khác thì
    lấy mtime mới. Nguồn theo thứ tự: sổ dataset/data/processed_content.json; các run_manifest.json trong logs/
    có ghi hash đầu vào (thời điểm bắt đầu lượt sớm nhất có cùng hash); mtime của file."""
    global _CONTENT_SINCE
    if _CONTENT_SINCE is not None:
        return _CONTENT_SINCE
    import json
    from datetime import datetime
    ledger = json.loads(CONTENT_LEDGER.read_text(encoding="utf-8")) if CONTENT_LEDGER.exists() else {}
    manifests = []
    for m in sorted(paths.LOGS.rglob("run_manifest.json")) if paths.LOGS.is_dir() else []:
        try:
            d = json.loads(m.read_text(encoding="utf-8"))
            t = datetime.fromisoformat(d["started"]).timestamp()
            manifests += [(os.path.basename(e["path"]), e["sha256"], t, m.relative_to(paths.ROOT).as_posix())
                          for e in d.get("input_code_config", [])]
        except (OSError, ValueError, KeyError, TypeError):
            continue
    out = {}
    for f in sorted(paths.PROCESSED.glob("integrated_*.csv")):
        h = _sha256(f)
        e = ledger.get(f.name)
        if e and e["sha256"] == h:
            since, src = e["since"], e["source"]
        else:
            since, src = f.stat().st_mtime, "mtime"
            for name, mh, t, run in manifests:
                if name == f.name and mh == h and t < since:
                    since, src = t, run
        out[f.name] = since
        ledger[f.name] = {"sha256": h, "since": since, "source": src}
    CONTENT_LEDGER.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _CONTENT_SINCE = out
    return out


def _fresh(path: str, ref: str) -> bool:
    """Kết quả mô hình mới so với NỘI DUNG file processed (theo SHA-256, không theo mtime của processed):
    được tạo sau thời điểm sớm nhất đã biết của nội dung hiện tại. Ghi lại processed y hệt không làm kết quả cũ."""
    since = _content_since().get(os.path.basename(ref))
    return os.path.exists(path) and since is not None and os.path.getmtime(path) >= since


def check_9_eval_exclude_not_feature() -> None:
    import json
    print("\n[CHECK 9] eval_exclude (nhìn tương lai) không nằm trong feature của bất kỳ mô hình nào")
    if is_excluded("eval_exclude") and not is_excluded("sessions_to_expiry"):
        _ok("feature_policy: eval_exclude bị loại, sessions_to_expiry là feature")
    else:
        _fail("feature_policy: eval_exclude phải bị loại và sessions_to_expiry phải được dùng")

    # Tensor (13/13b/13c): eval_exclude phải nằm ở metadata, số chiều X = số cột không bị loại
    for sub, base in TENSOR_DIRS.items():
        if not os.path.isdir(base):
            _warn(f"tensors/{sub} không tồn tại — bỏ qua")
            continue
        bad = []
        n_folders = 0
        for win_dir in sorted(d for d in os.listdir(base) if d.startswith("win_")):
            for ds in sorted(os.listdir(os.path.join(base, win_dir))):
                folder = os.path.join(base, win_dir, ds)
                meta_path = os.path.join(folder, "train_metadata.parquet")
                if not os.path.isfile(meta_path):
                    continue
                n_folders += 1
                meta = pd.read_parquet(meta_path)
                allowed = [c for c in meta.columns if not is_excluded(c)]
                st = os.path.join(folder, "X_train_static.npy")
                d = np.load(os.path.join(folder, "X_train_dynamic.npy"), mmap_mode="r").shape[2] \
                    + (np.load(st, mmap_mode="r").shape[1] if os.path.exists(st) else 0)
                if "eval_exclude" not in meta.columns or "eval_exclude" in allowed or d != len(allowed):
                    bad.append(f"{win_dir}/{ds}")
        if bad:
            _fail(f"tensors/{sub}: eval_exclude có thể lọt vào X ở {bad}")
        else:
            _ok(f"tensors/{sub}: {n_folders} thư mục — eval_exclude chỉ ở metadata, D(X) = số cột feature")

    # Danh sách feature đã lưu của các mô hình bảng (14*, 15*, 22)
    for sub in TABULAR_DIRS:
        for fname in INTEGRATED_FILES:
            path = os.path.join(MODELS_DIR, sub, f"feature_cols_{fname.replace('.csv', '')}.json")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                cols = json.load(f)
            if "eval_exclude" in cols:
                _fail(f"{sub}/{os.path.basename(path)} chứa eval_exclude")
            elif not _fresh(path, os.path.join(INTEGRATED_DIR, fname)):
                _warn(f"{sub}/{os.path.basename(path)} cũ hơn nội dung processed hiện tại — mô hình chưa chạy lại")
            elif "sessions_to_expiry" not in cols:
                _fail(f"{sub}/{os.path.basename(path)} thiếu sessions_to_expiry")
            else:
                _ok(f"{sub}/{os.path.basename(path)} — không có eval_exclude, có sessions_to_expiry")


def check_10_sessions_to_expiry() -> None:
    print("\n[CHECK 10] sessions_to_expiry — số nguyên, không âm, không NaN")
    for fname in INTEGRATED_FILES:
        df = _load_integrated(fname)
        if df is None:
            continue
        if "sessions_to_expiry" not in df.columns or "eval_exclude" not in df.columns:
            _fail(f"{fname} thiếu sessions_to_expiry hoặc eval_exclude")
            continue
        s = df["sessions_to_expiry"]
        if s.isna().any() or (s < 0).any() or not np.allclose(s, s.round()):
            _fail(f"{fname} sessions_to_expiry: NaN={int(s.isna().sum())}, âm={int((s < 0).sum())}")
        else:
            _ok(f"{fname} sessions_to_expiry trong [{int(s.min())}, {int(s.max())}], "
                f"eval_exclude={int((~expiry_policy.eval_keep(df)).sum())}/{len(df)} dòng")


def check_11_eval_row_counts() -> None:
    import json
    print("\n[CHECK 11] Số dòng val/test sau lọc sắp đáo hạn — khớp config và khớp số mô hình đã dùng")
    expected = expiry_policy.load_config()["expected_eval_rows"]
    for fname in INTEGRATED_FILES:
        df = _load_integrated(fname)
        if df is None or "eval_exclude" not in df.columns:
            continue
        tag = fname.replace("integrated_", "").replace(".csv", "")
        c = _split_eval_counts(df, fname)
        exp_test = expected[tag]["test"]
        msg = f"{tag}: val {c['val_kept']}/{c['val_total']}, test {c['test_kept']}/{c['test_total']} (kỳ vọng test {exp_test})"
        (_ok if c["test_kept"] == exp_test else _fail)(msg)

        ref = os.path.join(INTEGRATED_DIR, fname)
        # Mô hình bảng: results JSON ghi số dòng val/test đã dùng
        for sub in TABULAR_DIRS[:-1]:
            path = os.path.join(MODELS_DIR, sub, f"results_integrated_{tag}.json")
            if not _fresh(path, ref):
                _warn(f"  {sub}/{tag}: results cũ hơn nội dung processed hiện tại — chưa kiểm được")
                continue
            ef = json.load(open(path)).get("eval_filter", {})
            if ef.get("val_kept") == c["val_kept"] and ef.get("test_kept") == c["test_kept"]:
                _ok(f"  {sub}/{tag}: mô hình dùng val {ef['val_kept']}, test {ef['test_kept']}")
            else:
                _fail(f"  {sub}/{tag}: eval_filter={ef} khác {c}")
        # Mô hình chuỗi: số mẫu chấm điểm = số dòng giữ lại trong metadata của cửa sổ đã chọn
        for sub, tdir in SEQ_DIRS.items():
            path = os.path.join(MODELS_DIR, sub, f"results_integrated_{tag}.json")
            if not _fresh(path, ref):
                _warn(f"  {sub}/{tag}: results cũ hơn nội dung processed hiện tại — chưa kiểm được")
                continue
            res = json.load(open(path))
            folder = os.path.join(TENSOR_DIRS[tdir], f"win_{res.get('best_window')}", f"integrated_{tag}")
            n_exp = {sp: int(expiry_policy.eval_keep(pd.read_parquet(os.path.join(folder, f"{sp}_metadata.parquet"))).sum())
                     for sp in ("val", "test")}
            n_got = {sp: res["splits"][sp]["n_samples"] for sp in ("val", "test")}
            (_ok if n_got == n_exp else _fail)(f"  {sub}/{tag} (win={res.get('best_window')}): chấm {n_got}, kỳ vọng {n_exp}")


# ═══════════════════════════════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════════════════════════════
def run_all_checks() -> None:
    print("=" * 55)
    print("  DS108 PIPELINE SANITY CHECKS")
    print("=" * 55)

    checks = [
        check_1_no_nan,
        check_2_no_overlap,
        check_3_no_target_leak,
        check_4_shape_consistency,
        check_5_scaler_range,
        check_6_base_rate,
        check_7_date_monotonic,
        check_8_return_future_direction,
        check_9_eval_exclude_not_feature,
        check_10_sessions_to_expiry,
        check_11_eval_row_counts,
    ]

    for fn in checks:
        try:
            fn()
        except Exception as e:
            _fail(f"Unexpected error in {fn.__name__}: {e}")

    total = _n_pass + _n_fail
    print(f"\n{'=' * 55}")
    print(f"  SUMMARY: {_n_pass} PASSED, {_n_fail} FAILED"
          + (f", {_n_warn} WARN" if _n_warn else ""))
    print(f"{'=' * 55}")

    if _n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    run_all_checks()
