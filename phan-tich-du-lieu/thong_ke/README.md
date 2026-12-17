# phan-tich-du-lieu/thong_ke — Phân tích thống kê (Nhiệm vụ 1–3)

Phần bổ sung cho repository UIT-CocoFarm. **Không sửa** pipeline, notebook gốc (`phan-tich-du-lieu/01_…04_…`) hay dữ liệu gốc.

## Nội dung

| File | Nội dung |
|---|---|
| `pda_common.py` | Hàm dùng chung: đọc dữ liệu (qua `dataset/src/paths.py`), vai trò/nhóm biến (theo `feature_policy.py`), gom nhóm point-in-time, HAC, block bootstrap, BH-FDR, effect size, lưu output |
| `01_audit_du_lieu.ipynb` | Audit GitHub × Kaggle: phiên bản (SHA-256), kích thước, NaN/trùng/liên tục, kiểm chứng công thức nhãn, vai trò biến, tự tương quan, `eval_exclude` theo tháng, tính dừng |
| `02_muc_tieu_va_so_sanh_nhom.ipynb` | Mục tiêu – câu hỏi – giả thuyết; mô tả MT1; 5 cách gom nhóm; thống kê nhóm + CI block bootstrap; χ² + logit-HAC |
| `03_phan_tich_hai_bien.ipynb` | Spearman/Pearson + HAC, BH-FDR, ổn định, độ nhạy daily/lọc, tương quan chéo theo độ trễ, quan hệ đồng thời |
| `04_phan_tich_nhieu_bien.ipynb` | Tương quan, VIF, OLS-HAC đa biến, Wald theo nhóm biến, R² ngoài mẫu, FE tháng, tương tác, ổn định hệ số, PCA thời tiết |
| `05_anova.ipynb` | A1 (mùa vụ), A2 (ENSO), A3 (mùa vụ × chế độ biến động): F, Welch, Kruskal–Wallis, biến giả + HAC (chính), block bootstrap, Games–Howell, độ nhạy, phân tích theo đợt ENSO |
| `06_findings_log_va_kiem_toan.ipynb` | Findings Log hợp nhất, kiểm tra tự động (rò rỉ, point-in-time, tham chiếu file), kiểm toán chất lượng, ma trận hoàn thành |
| `07_mo_hinh_du_bao.ipynb` | Dự báo \|r\| tuần tới: đường trung bình, naive, hồi quy tuyến tính, LSTM (bỏ qua nếu không có PyTorch); MAE, RMSE, R² ngoài mẫu; H19; trả lời 6 câu về thang đo |
| `08_du_lieu_dashboard.ipynb` | Xuất 9 CSV cho dashboard HTML vào `outputs/dashboard/` (đọc kết quả của 09, nên chạy sau 09) |
| `09_thang_do_trong_so.ipynb` | Thang đo có trọng số Score_w (theo metric Kaggle ts-forecasting), hồi quy có trọng số, shrinkage, permutation importance theo biến/nhóm biến/hai nửa test; H20 |
| `*.py` cùng tên | Mã nguồn dạng text của notebook (jupytext percent format), dễ đọc diff |
| `build_report.py` + `bao_cao_template.md` | Sinh `../bao_cao/bao_cao_phan_tich_thong_ke.md`; mọi con số đọc từ `outputs/` |
| `run_all.sh` | Xóa `outputs/`, chạy lại 9 notebook theo thứ tự, sinh báo cáo |
| `outputs/tables/*.csv`, `outputs/figures/H01–H20.png`, `outputs/findings_log.{csv,md}`, `outputs/dashboard/*.csv` | Kết quả |

## Chạy lại

```bash
pip install -r requirements.txt statsmodels pingouin seaborn jupytext nbconvert ipykernel tabulate
pip install torch   # tùy chọn, chỉ cho phần LSTM của notebook 07
# Tải 4 file integrated_*.csv từ Kaggle, đặt vào dataset/data/processed/
bash phan-tich-du-lieu/thong_ke/run_all.sh
```

Đã kiểm chứng: 9 notebook chạy từ đầu đến cuối trên dữ liệu sạch (`outputs/` bị xóa trước khi chạy), 0 lỗi; các phép bootstrap dùng
seed cố định (`pc.SEED`) nên kết quả tái lập được. Phiên bản thư viện lúc chạy: `outputs/version_info.json`.

## Quy ước

* r = 100 × `return_future` (lợi suất h kỳ tới, giá USD đã khử roll); |r| = độ lớn biến động kỳ tới. Cả hai là thông tin **tương lai**:
  chỉ dùng làm biến kết quả.
* Biến giải thích và biến chia nhóm chỉ dùng thông tin tại hoặc trước t. `eval_exclude` chỉ dùng để lọc mẫu trong phân tích độ nhạy.
* Weekly là mẫu kiểm định chính; daily (lợi suất 7 phiên chồng lấn) chỉ là độ nhạy với HAC lag 14.
