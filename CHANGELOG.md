# CHANGELOG — DS108

Cập nhật tổng hợp: 13/11/2026. Nguồn được dẫn tại từng mục; số do người dùng cung cấp được chú thích riêng. “Không có” nghĩa là nguồn chưa cung cấp số liệu/xác nhận; không suy diễn kết quả chạy hoàn tất. Các mốc v1 và 05/11 do yêu cầu tổng hợp đặt ra, có giới hạn bằng chứng như dưới đây.

## v1 — 06/2026 (mốc tổng hợp)

- **Đổi gì:** phiên bản nền, nhãn lợi suất tính trên giá hợp đồng × tỷ giá BRL; pipeline phân loại, hồi quy, stacking và backtest.
- **Vì sao:** kết hợp thị trường, thời tiết, vĩ mô và mùa vụ để dự báo nông sản.
- **Trước → sau:** số dòng trước v1: **không có**. Báo cáo v1 ghi coffee daily/weekly: **2.832/724**, corn daily/weekly: **3.654/700**. AUC LightGBM tương ứng: **0,405/0,404/0,475/0,598**.
- **Khoảng ngày tích hợp:** README v1 (bản lưu trữ nội bộ) ghi daily **2011-02-14 → 2025-12-19**, weekly **2011-02-14 → 2025-12-29** cho cả hai cây trồng. Phần đầu README chỉ tóm tắt mốc kết thúc daily. Phạm vi ingestion là 2010–2026; ngày phát hành trong 06/2026 chưa được nguồn xác nhận.

## 05/11/2026 — Mở rộng dữ liệu và sửa mục tiêu dự báo

- **Đổi gì:** cấu hình đầu vào mở rộng **2003–2026**; khử bước nhảy roll; chuyển nhãn sang lợi suất giá USD đã khử roll; loại cột mức giá khỏi X; thêm COT, liên thị trường và ENSO.
- **Vì sao:** giảm ảnh hưởng tỷ giá/roll lên nhãn và dùng đặc trưng phù hợp hơn với mô hình. CLAUDE ghi nhãn BRL cũ lệch hướng USD ở **12–19%** mẫu.
- **Trước → sau:** giá thô × BRL → `Close_rolladj` bằng USD; số dòng đo riêng ngày 05/11: **không có**. So sánh corn_daily, AUC walk-forward 2019–2025: **BRL 0.547 → USD 0.498** — theo báo cáo lượt chạy 05/11, không còn file log gốc (số do người dùng cung cấp; chưa xác minh độc lập). Nguồn hiện hành ghi đầu vào từ **01/01/2003**, kết thúc loại trừ **01/11/2026**; sau warm-up bắt đầu khoảng **04/2004**.
- **Giới hạn ngày:** Tài liệu nội bộ của dự án xác nhận các thay đổi, nhưng không ghi ngày 05/11 cho toàn bộ nhóm này. Không quy mọi chênh lệch v1/v2 cho riêng lần sửa này.

## 11/11/2026 — Sửa rò rỉ và chạy lại phần phụ thuộc

- **Đổi gì:** ACU chỉ gắn cờ, bỏ nội suy giá; CCF chỉ dùng train; USDA có hiệu lực sau `week_ending + 2 ngày`, PSD niên vụ Y từ **01/07/Y+1**. Sửa MIQR tuần tự, embargo validation nội bộ, stacking và ngưỡng backtest tính trên validation.
- **Vì sao:** tránh dùng tương lai trong xử lý đầu vào, chọn đặc trưng và chọn ngưỡng. PSD vẫn là snapshot sửa hồi tố, chưa chứng minh dữ liệu point-in-time.
- **Trước → sau:** số dòng giữ nguyên **5.648/1.167/5.655/1.167** (coffee daily/weekly, corn daily/weekly); số cột **156/139/160/143 → 157/140/161/144**. Nhãn binary đổi lần lượt **2/2/0/0**. AUC LightGBM test: **0,5182/0,4640/0,4730/0,5567 → 0,5045/0,4550/0,4687/0,4747**.
- **Kiểm chứng sau:** **64 PASSED, 0 FAILED, 12 WARN**, 7 kiểm tra nhân quả qua; 30 file thời tiết giữ nguyên hash. Kết quả kiểm chứng trước: **không có**. CCF dùng **815 dòng train** mỗi cây trồng, không chọn feature để shift. Nguồn: [đối chiếu leakfix](dataset/docs/leakfix_20261111/DS108_LEAKFIX_COMPARISON_20261111.md), [báo cáo v2](dataset/docs/PIPELINE_REPORT_v2.md).

## 12/11/2026 — Kiểm chứng nhãn và bổ sung lọc gần đáo hạn (chạy lại mô hình 13/11)

- **Đổi gì:** kiểm tra công thức/căn ngày nhãn; thêm `eval_exclude`, `sessions_to_expiry` và mask đánh giá. CLAUDE ghi vùng loại coffee **20 phiên**, corn **10 phiên** trước LTD, cộng LTD và phiên sau. Giữ train; lọc validation/test; `eval_exclude` không được vào X.
- **Vì sao:** nhãn chạm phiên hợp đồng sắp đáo hạn, thanh khoản thấp có thể không đại diện giá giao dịch được.
- **Chọn N:** N được chốt theo thanh khoản, **trước khi có bất kỳ kết quả AUC nào sau lọc** (bảng quét lúc 10:44 ngày 12/11; mô hình sau lọc đầu tiên chạy từ 11:12 ngày 12/11). Tiêu chí: N nhỏ nhất mà vùng loại phủ gần hết phiên thanh khoản rất thấp (Volume < 10% trung vị 60 phiên): coffee N=20 phủ **97,7%**, corn N=10 phủ **98,9%** ([bảng quét](dataset/docs/label_check_20261112/expiry_filter_scan.csv)).
- **Kiểm tra nhãn:** sai lệch **0/5.641**, **0/5.648**, **0/1.166**, **0/1.166** (coffee daily, corn daily, coffee weekly, corn weekly); sai số return tối đa **5,38e-16**. Nhãn daily có đầu/cuối thanh khoản rất thấp: coffee **49,9%**, corn **26,8%** ([báo cáo nhãn](dataset/docs/label_check_20261112/label_check_report.txt)).
- **Trước → sau, lượt 13/11** (`logs/rerun_20261113/run_manifest.json`: 25 bước rc=0, hash đầu vào không đổi; `00_sanity_checks`: **152 PASSED, 0 FAILED, 12 WARN**, 12 WARN đều là scaler test ngoài [0,1]). Ranh giới chia và train giữ nguyên; chỉ bỏ dòng `eval_exclude` khỏi val/test.

  | Dataset | Val (dòng) | Test (dòng) | Tỷ lệ dương test |
  |---|---|---|---|
  | coffee daily | 558 → 235 | 1.130 → 474 | 0,344 → 0,378 |
  | coffee weekly | 116 → 50 | 234 → 109 | 0,312 → 0,349 |
  | corn daily | 559 → 350 | 1.131 → 695 | 0,194 → 0,176 |
  | corn weekly | 116 → 74 | 234 → 154 | 0,256 → 0,221 |

  AUC test, lượt 11/11 trên test không lọc → lượt 13/11 trên test đã lọc (coffee daily / coffee weekly / corn daily / corn weekly):

  | Mô hình | Trước | Sau |
  |---|---|---|
  | LightGBM | 0,505 / 0,455 / 0,469 / 0,475 | 0,564 / 0,475 / 0,494 / **0,630** |
  | RF | 0,522 / 0,472 / 0,529 / 0,584 | 0,493 / 0,487 / 0,543 / 0,587 |
  | LSTM | 0,472 / 0,539 / 0,519 / 0,582 | 0,527 / 0,397 / 0,539 / **0,649** |
  | TCN | 0,526 / 0,554 / 0,498 / 0,518 | 0,455 / 0,583 / **0,612** / **0,656** |
  | Stacking | 0,476 / 0,554 / 0,499 / 0,548 | 0,456 / 0,583 / 0,515 / **0,659** |

  Số cặp có cận dưới CI 95% (block bootstrap) > 0,5: **1/20 → 5/20** (in đậm). Forward 2026: **0/20 → 2/20**. CI Sharpe của cả 3 chiến lược chính vẫn chứa 0.
- **Lưu ý khi đọc kết quả:** (1) test sau lọc nhỏ — weekly chỉ còn 109/154 dòng, forward 2026 chỉ 20–126 dòng, CI rộng; (2) 2026 chưa xác nhận: forward 2026 chỉ 2/20 cặp có cận dưới CI > 0,5 và đều dựa trên 86 và 20 dòng; (3) so sánh nhiều lần: 20 cặp mô hình × dataset, chưa hiệu chỉnh đa kiểm định nên 5/20 chưa phải bằng chứng chắc chắn; (4) phần tăng đến từ cả bộ lọc lẫn mô hình mới (thêm `sessions_to_expiry`, val đã lọc): trên test **không lọc**, LightGBM/LSTM/TCN/stacking mới đã đạt 0,58–0,59 ở corn weekly (trước 0,48–0,58). Stacking coffee weekly trùng hệt TCN (meta-learner gần như chỉ dùng TCN).

## 13/11/2026 — Chuyển sang cấu trúc ba phần

- **Đổi gì:** tách project thành `dataset/` (01 → 12, kiểm chứng, tài liệu, paper, bản phát hành), `phan-tich-du-lieu/` (notebook), `hoc-may-thong-ke/` (13 → 18, 21, 25, báo cáo 20) và `archive/` (19*, 22–24, 04b, 20b, runner cũ, 65 file raw cũ trong `archive/raw_cu/`). Mọi thư mục định nghĩa một lần trong `dataset/src/paths.py`; runner mới `dataset/run_pipeline.py` chạy 01 → 12 với 11 → 12 → 11. Tên dữ liệu: `data/preprocessed` → `dataset/data/interim`, `data/integrated` → `dataset/data/processed`; `lag_config_*.json` chuyển vào `dataset/config/`.
- **Vì sao:** tách rõ dữ liệu, phân tích và mô hình; gom các phần không còn chạy vào lưu trữ trước khi dọn dung lượng.
- **Kiểm chứng** (mốc: lượt 13/11, `logs/restructure_20261113/`): 1.287 file chuyển giữ nguyên SHA-256; chạy lại 08 → 11 → 12 → 11 bằng runner mới cho 4 file processed **giống hệt** hash lượt 13/11, 42 file interim và 2 `lag_config` giống hệt; `00_sanity_checks`: **0 FAILED**; LightGBM corn weekly / coffee daily ở vị trí mới cho AUC test **0,630270 / 0,563583**, trùng lượt 13/11, file dự đoán trùng từng byte.

