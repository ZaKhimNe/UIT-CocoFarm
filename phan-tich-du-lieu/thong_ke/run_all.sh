#!/usr/bin/env bash
# Chạy lại toàn bộ phân tích từ đầu (yêu cầu dữ liệu Kaggle ở dataset/data/processed/).
set -euo pipefail
cd "$(dirname "$0")"
rm -rf outputs
for nb in 01_audit_du_lieu 02_muc_tieu_va_so_sanh_nhom 03_phan_tich_hai_bien 04_phan_tich_nhieu_bien 05_anova 06_findings_log_va_kiem_toan 07_mo_hinh_du_bao 08_du_lieu_dashboard 09_thang_do_trong_so; do
  echo ">> $nb"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "$nb.ipynb"
done
python build_report.py
echo "Hoàn tất. Kết quả: outputs/ và ../bao_cao/bao_cao_phan_tich_thong_ke.md"
