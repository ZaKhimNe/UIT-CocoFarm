"""
paths.py — nơi DUY NHẤT định nghĩa thư mục gốc và mọi thư mục của project
==========================================================================
Cấu trúc:
  <gốc>/dataset/            dữ liệu + code tạo dữ liệu (01 → 12), kiểm chứng, tài liệu, paper, bản phát hành
  <gốc>/phan-tich-du-lieu/  notebook phân tích — chỉ ĐỌC dataset/data/
  <gốc>/hoc-may-thong-ke/   tensor, mô hình (13 → 18, 21, 25, 20) — chỉ ĐỌC dataset/data/
  <gốc>/archive/            mục đã lưu trữ (backtest/hurdle, LLM/ablation, runner cũ, raw cũ)

Mỗi script chỉ cần một dòng để tìm file này (sys.path tới dataset/src), rồi `import paths`.
Khi import, file này thêm dataset/src/integration vào sys.path để dùng feature_policy / expiry_policy.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # <gốc>/dataset/src/paths.py

# ── dataset/ ──────────────────────────────────────────────────────────────────
DATASET   = ROOT / "dataset"
CONFIG    = DATASET / "config"                      # coordinates.json, expiry_policy.json, lag_config_{crop}.json
SRC       = DATASET / "src"
INGESTION_SRC     = SRC / "ingestion"
PREPROCESSING_SRC = SRC / "preprocessing"
INTEGRATION_SRC   = SRC / "integration"
VALIDATION_SRC    = SRC / "validation"
DATA      = DATASET / "data"
RAW       = DATA / "raw"                            # đầu ra 01–04
INTERIM   = DATA / "interim"                        # đầu ra 05–10 (tên cũ: preprocessed)
PROCESSED = DATA / "processed"                      # đầu ra 11: integrated_{crop}_{freq}.csv
DOCS      = DATASET / "docs"                        # PIPELINE_REPORT_v2.md, biên bản kiểm chứng
LAG_PLOTS = DOCS / "lag_analysis"                   # biểu đồ CCF của 12 (khi có matplotlib)
PAPER     = DATASET / "paper"
FIGURES   = PAPER / "figures"
RELEASE   = DATASET / "release"

# ── hoc-may-thong-ke/ ─────────────────────────────────────────────────────────
ML        = ROOT / "hoc-may-thong-ke"
ML_SRC    = ML / "src"
TENSORS   = ML / "data" / "tensors"
TENSORS_BINARY = TENSORS / "binary"                 # 13
TENSORS_MC     = TENSORS / "multiclass_soft"        # 13b
TENSORS_REG    = TENSORS / "regression"             # 13c
MODELS    = ML / "models"                           # 14–18 (b, c), 21, 25

# ── archive/ (chỉ đọc) ────────────────────────────────────────────────────────
ARCHIVE   = ROOT / "archive"
ARCHIVE_BACKTEST_MODELS = ARCHIVE / "backtest_hurdle" / "models"   # 19*, 22, 23, 24
ARCHIVE_ABLATION_MODELS = ARCHIVE / "llm_ablation" / "models"      # ablation (20b)

LOGS      = ROOT / "logs"

if str(INTEGRATION_SRC) not in sys.path:
    sys.path.insert(0, str(INTEGRATION_SRC))
