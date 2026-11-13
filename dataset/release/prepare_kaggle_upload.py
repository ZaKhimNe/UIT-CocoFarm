"""
prepare_kaggle_upload.py
========================
Chuẩn bị 4 integrated CSVs cho Kaggle upload:
- Xóa target columns (không upload labels)
- Giữ lại features + Date index
- Lưu vào dataset/release/

Chạy: python dataset/release/prepare_kaggle_upload.py
"""

import pandas as pd
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py

INTEGRATED_DIR = str(paths.PROCESSED)
OUTPUT_DIR     = str(paths.RELEASE)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Columns cần xóa trước khi upload
DROP_COLS = [
    "target_binary", "target_soft", "target_reg",
    "target", "target_mc_down", "target_mc_flat", "target_mc_up",
    "target_multiclass",
    "return_future",          # raw target, derived from Close
]

DATASETS = [
    "integrated_coffee_daily.csv",
    "integrated_coffee_weekly.csv",
    "integrated_corn_daily.csv",
    "integrated_corn_weekly.csv",
]

for fname in DATASETS:
    path = os.path.join(INTEGRATED_DIR, fname)
    if not os.path.exists(path):
        print(f"WARNING Not found: {path}")
        continue

    df = pd.read_csv(path)
    original_cols = len(df.columns)

    # Xóa target columns
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Sanity check: không còn cột target nào
    remaining_targets = [c for c in df.columns if c.startswith("target") or c == "return_future"]
    if remaining_targets:
        print(f"  ERROR — còn target cols: {remaining_targets}")
        continue

    # Lưu
    out_path = os.path.join(OUTPUT_DIR, fname)
    df.to_csv(out_path, index=False)

    print(f"OK {fname}: {len(df)} rows x {len(df.columns)} features "
          f"(dropped {len(cols_to_drop)} target cols from {original_cols})")

print(f"\nOutput: {OUTPUT_DIR}/")
print("Upload các file sau lên Kaggle:")
for fname in DATASETS:
    print(f"  - {os.path.join(OUTPUT_DIR, fname)}")
print(f"  - {OUTPUT_DIR}/README.md")
