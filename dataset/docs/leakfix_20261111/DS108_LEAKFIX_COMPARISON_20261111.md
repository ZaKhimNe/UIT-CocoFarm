# DS108 — Kết quả sửa rò rỉ và chạy lại ngày 11/11/2026

Mốc **cũ**: `trash/backup_pre_leakfix_20261111/`. Mốc **mới**: kết quả chuỗi chạy tiếp, ghi trong `logs/rerun_20261111/*_resume.log`. Không commit, không sửa paper và không upload Kaggle.

Chuỗi trước báo ALL DONE nhưng bước 25 trả mã 127. Lần tiếp tục đã chạy lại 25 thành công, sau đó sửa các điểm phát hiện thêm và chạy lại toàn bộ phần phụ thuộc để kết quả khớp mã nguồn.

## Kiểm tra sau chạy

- `SUMMARY: 64 PASSED, 0 FAILED, 12 WARN`.
- 4 integrated CSV không NaN/inf, ngày tăng dần và không trùng.
- Close/High/Low trong daily market bằng dữ liệu thô ở cùng ngày; logic roll giữ nguyên theo AST.
- 7 kiểm tra hồi quy về nhân quả đã qua, gồm chặn mạng/LLM khi chạy 04b từ cache.
- 12 WARN trong sanity đều là giá trị test vượt miền [0,1] của scaler fit trên train; không clip hoặc fit lại trên test.
- Hash toàn bộ file đã có trong DS108/ và kaggle_dataset/ không đổi so với lúc nhận tiếp công việc.
- 23 và 24 dùng venv; các bước khác dùng py -3.14. Script điều phối dừng khi phát hiện lỗi.

| Dataset | Dòng cũ → mới | Cột cũ → mới | Khoảng ngày cũ = mới | Nhãn đổi / ngày chung | % đổi |
|---|---|---|---|---|---|
| coffee_daily | 5648 → 5648 | 156 → 157 | 2004-04-30 – 2026-10-21 | 2/5648 | 0.035% |
| coffee_weekly | 1167 → 1167 | 139 → 140 | 2004-06-21 – 2026-10-26 | 2/1167 | 0.171% |
| corn_daily | 5655 → 5655 | 160 → 161 | 2004-04-30 – 2026-10-21 | 0/5655 | 0.000% |
| corn_weekly | 1167 → 1167 | 143 → 144 | 2004-06-21 – 2026-10-26 | 0/1167 | 0.000% |

Danh sách ngày đổi nhãn: `changed_binary_labels.csv`.

CCF chỉ dùng 70% đầu trừ 1 dòng embargo:

- coffee: 815 dòng, cuối train 2020-01-27 00:00:00+00:00; `shift_feature` = []; 3 lag không ổn định.
- corn: 815 dòng, cuối train 2020-01-27 00:00:00+00:00; `shift_feature` = []; 19 lag không ổn định.

Độ trễ sinh học 34/9 tuần vẫn là giả định được gán cứng, không phải lag được CCF lựa chọn. Chúng chỉ shift về quá khứ. `extract_wavelet_trend` thực chất là `ewm(adjust=False)` nên nhân quả.

## a. Ngày bị ACU gắn cờ

Các ngày dưới đây là phiên nghi bất thường t. Cờ chẩn đoán ở 08 chỉ xuất hiện ở phiên t+1 và bị loại khỏi feature. 08/09 chỉ ghi log; không nội suy hay thay Close/High/Low.

### 08_market_acu_filter

- **coffee** — [ACU Close] 4 phiên bị gắn cờ (giữ nguyên giá): 2004-11-15, 2014-05-15, 2015-03-03, 2026-07-06
- **coffee** — [ACU High] 1 phiên bị gắn cờ (giữ nguyên giá): 2004-11-15
- **coffee** — [ACU Low] 1 phiên bị gắn cờ (giữ nguyên giá): 2022-05-11
- **corn** — [ACU Close] 2 phiên bị gắn cờ (giữ nguyên giá): 2008-12-05, 2022-02-25
- **corn** — [ACU High] 2 phiên bị gắn cờ (giữ nguyên giá): 2008-10-27, 2021-07-13
- **corn** — [ACU Low] 0 phiên bị gắn cờ (giữ nguyên giá): -

### 09_macro_preprocessing

- **USD/BRL** — [ACU USD/BRL Close] 26 phiên bị gắn cờ (giữ nguyên giá): 2006-05-08, 2006-07-14, 2006-08-16, 2007-08-16, 2008-10-08, 2008-10-09, 2008-10-10, 2008-10-14, 2008-10-16, 2008-10-22, 2008-12-11, 2009-03-16, 2009-10-23, 2010-03-02, 2010-08-30, 2010-09-06, 2010-09-20, 2010-10-04, 2010-10-18, 2010-11-01, 2012-01-27, 2015-09-24, 2017-05-19, 2017-07-03, 2018-11-26, 2020-05-11
- **USD/BRL** — [ACU USD/BRL High] 12 phiên bị gắn cờ (giữ nguyên giá): 2004-01-14, 2008-10-16, 2008-10-23, 2008-11-27, 2008-12-05, 2009-08-28, 2013-09-09, 2013-09-23, 2020-03-12, 2020-03-13, 2024-12-25, 2025-03-04
- **USD/BRL** — [ACU USD/BRL Low] 16 phiên bị gắn cờ (giữ nguyên giá): 2003-12-23, 2006-07-14, 2006-08-03, 2006-08-15, 2006-09-11, 2006-09-27, 2006-10-04, 2006-11-02, 2006-11-21, 2006-11-24, 2006-11-27, 2006-12-06, 2006-12-07, 2015-09-24, 2020-03-12, 2020-03-13

## b. AUC test — 5 mô hình × 4 dataset (binary)

Mỗi ô: cũ → mới. Số dòng dự đoán của từng mô hình có thể khác do cửa sổ và phép giao ngày khi stacking; `auc_binary_comparison.csv` có cả n cũ/mới.

| Dataset | LightGBM | RF | LSTM | TCN | Stacking |
|---|---|---|---|---|---|
| coffee_daily | 0.5182 → 0.5045 | 0.5102 → 0.5225 | 0.5309 → 0.4723 | 0.5131 → 0.5261 | 0.5518 → 0.4756 |
| coffee_weekly | 0.4640 → 0.4550 | 0.4780 → 0.4721 | 0.5187 → 0.5389 | 0.5253 → 0.5542 | 0.5258 → 0.5543 |
| corn_daily | 0.4730 → 0.4687 | 0.5243 → 0.5292 | 0.4751 → 0.5190 | 0.5454 → 0.4977 | 0.4612 → 0.4990 |
| corn_weekly | 0.5567 → 0.4747 | 0.5825 → 0.5842 | 0.5673 → 0.5825 | 0.5513 → 0.5176 | 0.5588 → 0.5480 |

AUC đa lớp (OvR macro) của 20 cặp tương ứng nằm trong `auc_multiclass_comparison.csv`. Kết quả hồi quy được đánh giá bằng MAE/RMSE/r, không có AUC; đối chiếu backtest hồi quy sau sửa 18c/19c nằm trong `regression_backtest_comparison.csv`.

## c. Forward 2026 và CI Sharpe

Forward: AUC [CI 95% block bootstrap], ngưỡng chốt trên validation. CSV kèm cả test trước 2026, F1, return chiến lược/B&H và excess return.

LightGBM **daily** dùng walk-forward: mô hình cho cửa sổ sau có thể train trên những dòng 2026 đã qua, với embargo. Vì vậy forward 2026 của LightGBM daily là đánh giá cập nhật tuần tự, không phải holdout dùng một mô hình cố định từ cuối 2025.

| Dataset | Model | AUC [CI] cũ | AUC [CI] mới | Return chiến lược cũ → mới |
|---|---|---|---|---|
| coffee_daily | lgbm | 0.6572 [0.509, 0.765] | 0.5735 [0.395, 0.724] | -2.9% → -2.9% |
| coffee_daily | lstm | 0.5729 [0.408, 0.766] | 0.5760 [0.396, 0.739] | -2.9% → +4.0% |
| coffee_daily | rf | 0.5567 [0.435, 0.700] | 0.5596 [0.438, 0.712] | -2.9% → -2.9% |
| coffee_daily | stack | 0.5666 [0.397, 0.749] | 0.5991 [0.423, 0.739] | +1.7% → +0.2% |
| coffee_daily | tcn | 0.5344 [0.318, 0.749] | 0.4650 [0.326, 0.628] | -8.3% → -2.9% |
| coffee_weekly | lgbm | 0.5295 [0.327, 0.739] | 0.5309 [0.304, 0.778] | -9.9% → -9.9% |
| coffee_weekly | lstm | 0.4872 [0.322, 0.694] | 0.5323 [0.308, 0.767] | -15.4% → -1.0% |
| coffee_weekly | rf | 0.4897 [0.295, 0.690] | 0.4812 [0.280, 0.679] | -3.6% → -3.6% |
| coffee_weekly | stack | 0.5538 [0.349, 0.733] | 0.6801 [0.430, 0.882] | -6.4% → +10.3% |
| coffee_weekly | tcn | 0.5692 [0.352, 0.749] | 0.6801 [0.430, 0.882] | +7.5% → +13.7% |
| corn_daily | lgbm | 0.4729 [0.278, 0.673] | 0.4917 [0.303, 0.688] | -6.1% → -6.1% |
| corn_daily | lstm | 0.4070 [0.223, 0.658] | 0.5303 [0.337, 0.711] | -20.9% → +9.9% |
| corn_daily | rf | 0.6022 [0.465, 0.749] | 0.5901 [0.458, 0.731] | -4.5% → -6.1% |
| corn_daily | stack | 0.3866 [0.241, 0.591] | 0.3384 [0.179, 0.499] | -20.9% → -6.1% |
| corn_daily | tcn | 0.5610 [0.323, 0.780] | 0.3527 [0.174, 0.526] | +3.6% → -6.1% |
| corn_weekly | lgbm | 0.6773 [0.436, 0.869] | 0.4424 [0.218, 0.668] | -10.0% → -9.3% |
| corn_weekly | lstm | 0.4515 [0.225, 0.711] | 0.4606 [0.205, 0.719] | +1.2% → +0.4% |
| corn_weekly | rf | 0.4545 [0.273, 0.674] | 0.4606 [0.271, 0.707] | -6.2% → -9.3% |
| corn_weekly | stack | 0.3788 [0.122, 0.641] | 0.4667 [0.111, 0.784] | +0.7% → -14.9% |
| corn_weekly | tcn | 0.4000 [0.179, 0.636] | 0.5030 [0.190, 0.787] | +0.0% → -9.6% |

Số cặp có cận dưới CI AUC > 0.5: **1/20 → 0/20**.

| Dataset / chiến lược | Sharpe [CI 95%] cũ | Sharpe [CI 95%] mới |
|---|---|---|
| coffee_daily / Stack | 0.7950 [-0.3266, 1.9158] | 0.4742 [-0.6683, 1.5827] |
| coffee_weekly / Binary RF | 0.5615 [-0.3589, 1.4893] | 0.5508 [-0.3717, 1.4385] |
| corn_daily / MC RF L/S | 0.3317 [-0.8023, 1.4505] | 0.5077 [-0.6067, 1.6373] |

CI Sharpe giữ nguyên phương pháp bootstrap ở bước 23 để so sánh cùng phương pháp; không diễn giải CI này như bằng chứng chắc chắn về hiệu quả giao dịch.

## d. Ablation 20b — Synthetic / LLM / Hybrid

| Dataset | Thí nghiệm | AUC cũ → mới | PR-AUC cũ → mới | F1 cũ → mới |
|---|---|---|---|---|
| coffee_daily | A_synthetic | 0.5182 → 0.5045 | 0.3560 → 0.3500 | 0.5132 → 0.5122 |
| coffee_daily | B_llm_only | 0.4807 → 0.4899 | 0.3412 → 0.3519 | 0.5132 → 0.5122 |
| coffee_daily | C_hybrid | 0.5076 → 0.4963 | 0.3508 → 0.3477 | 0.5132 → 0.5122 |
| coffee_weekly | A_synthetic | 0.4640 → 0.4550 | 0.2890 → 0.2876 | 0.4821 → 0.4771 |
| coffee_weekly | B_llm_only | 0.4218 → 0.4499 | 0.2904 → 0.2855 | 0.4682 → 0.4756 |
| coffee_weekly | C_hybrid | 0.4834 → 0.4463 | 0.3264 → 0.2827 | 0.4787 → 0.4706 |
| corn_daily | A_synthetic | 0.4730 → 0.4687 | 0.1951 → 0.1945 | 0.3244 → 0.3244 |
| corn_daily | B_llm_only | 0.4734 → 0.4937 | 0.1982 → 0.2055 | 0.3244 → 0.3244 |
| corn_daily | C_hybrid | 0.4833 → 0.4770 | 0.2033 → 0.1924 | 0.3244 → 0.3244 |
| corn_weekly | A_synthetic | 0.5567 → 0.4747 | 0.3245 → 0.2487 | 0.4029 → 0.4082 |
| corn_weekly | B_llm_only | 0.5432 → 0.5390 | 0.3149 → 0.2917 | 0.4082 → 0.3899 |
| corn_weekly | C_hybrid | 0.5097 → 0.5097 | 0.2733 → 0.2733 | 0.4082 → 0.4082 |

04b chạy với `--cache-only`, dùng cache USDA và 24 cache tín hiệu PSD; không gọi API/LLM. Dữ liệu ngô chỉ có hiệu lực từ week_ending + 2 ngày.

## e. Rà rò rỉ và các điểm bổ sung

| Vị trí | Phát hiện / xử lý |
|---|---|
| 05 MIQR | Tổng độ dài toàn block nhìn vào ngày phía sau. Đổi sang cumsum theo từng block. Trên dữ liệu hiện có, toàn bộ 30 file thời tiết đầu ra giữ nguyên hash. |
| 14 walk-forward | Đã embargo trước test; bổ sung horizon dòng trước validation nội bộ cho early stopping. |
| 18 binary | Bỏ fallback train trên nửa test khi thiếu val; ngưỡng so sánh base/simple average chỉ tune trên val. |
| 18c regression stacking | Bỏ rankdata toàn test. Fit CDF trên val, lưu rank_reference và áp cố định lên test. |
| 19c regression backtest | Bỏ percentile toàn test; ngưỡng 75% được tính từ val_predictions và giữ cố định. |
| 08/09 OHLC | Bỏ ép High/Low theo Close để giữ đúng giá gốc theo yêu cầu; đây là xử lý cùng phiên, không phải look-ahead. |
| 04b cache | Trước đó vẫn thử scrape CONAB. Thêm --cache-only, cache thiếu/hỏng phải lỗi và không gọi mạng/LLM. |

### Các mẫu grep còn lại

- `shift(-1)` ở 08/09: chỉ phục vụ log chẩn đoán; 08 dời cờ sang t+1 và feature_policy loại cờ khỏi X.
- `shift(-horizon)` ở 00 và `shift(shift_steps)` âm ở 11: tính/kiểm tra nhãn tương lai; mọi target*/return_future bị loại khỏi X và các biên split có embargo.
- `center=True` ở 06: làm mượt hồ sơ ngày-trong-năm của nền 2003–2018. Nền nằm trong train, không dùng val/test. Đây là phép fit trên train; không phải hồ sơ online từng ngày trong giai đoạn 2003–2018.
- `bfill` chỉ xuất hiện trong lời giải thích tại 04b; không có lời gọi. Không còn interpolate trong src/.
- Percentile ở 22/23/25 chỉ tóm tắt phân phối để báo cáo/CI; không được dùng để tạo feature hay chọn mô hình trên test.

### Giới hạn dữ liệu chưa thể loại bằng sửa phép shift

**PSD coffee là snapshot đã được sửa đổi về sau**, không có vintage từng thời điểm. Dời hiệu lực +1 năm chặn sai ngày ghi nhận, nhưng không chứng minh số liệu/signal đó đã biết ở thời điểm lịch sử. Ablation coffee B/C vì vậy còn rủi ro revision leakage; muốn loại hẳn phải có vintage hoặc bỏ các đặc trưng PSD này. Không tự thay bộ dữ liệu/thiết kế thí nghiệm trong lần chạy này.

Các nguồn macro/ONI cũng là snapshot lịch sử hiện có; lịch khả dụng được điều chỉnh trong mã, nhưng không có archive vintage để chứng minh không bị sửa hồi tố. Không kết luận toàn bộ nguồn là point-in-time tuyệt đối.

Ngoài ra, integration ghép weather ngày t và các bảng USD/BRL/VIX weekly theo nhãn ngày, chưa có timestamp phát hành trong phiên. Nếu thời điểm dự báo là ngay giá đóng cửa hợp đồng t, cần kiểm chứng từng nguồn đã có sẵn trước thời điểm đó; dữ liệu tổng hợp cả ngày hoặc đóng cửa muộn hơn có thể chưa khả dụng. Đây là giới hạn as-of cần lịch phát hành/timestamp và quy ước thời điểm dự báo để xác minh, không được coi việc join đúng ngày là bằng chứng đủ về khả dụng trong phiên.

### File đối chiếu

- `integrated_validation.csv`, `changed_binary_labels.csv`: số dòng/ngày và nhãn đổi.
- `auc_binary_comparison.csv`: 20 cặp AUC test.
- `auc_multiclass_comparison.csv`: 20 cặp AUC đa lớp; `regression_backtest_comparison.csv`: 20 backtest hồi quy.
- `forward_2026_comparison.csv`: 40 dòng (20 forward + 20 test trước 2026).
- `sharpe_ci_comparison.csv`, `ablation_comparison.csv`.
- `validation_summary.json`, `lag_config_audit.json`.
