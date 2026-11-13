# Báo Cáo Kết Quả Pipeline v2 — DS108
**Ngày chạy:** 2026-11-13  
**Dữ liệu:** Coffee (KC=F) & Corn (ZC=F) — Binary classification v2, 04/2004–10/2026  
**Target:** return 7 phiên (daily) / 1 tuần (weekly) của giá USD đã khử roll (`Close_rolladj`) > 2.5% (corn weekly 1.5%)  
**Feature:** mức giá không dừng bị loại khỏi đầu vào mô hình (`src/feature_policy.py`)  
**Đánh giá:** val/test bỏ các nhãn có khoảng [t, t+h] chạm vùng hợp đồng sắp đáo hạn (N phiên trước LTD + LTD + phiên sau; cà phê N=20, ngô N=10 — `src/expiry_policy.py`); train giữ mọi dòng. Backtest đứng ngoài thị trường ở các kỳ đó (cả buy & hold).

---

## 1. Dữ Liệu & Phân Chia

| Dataset | Total | Train | Val (lọc/tổng) | Test (lọc/tổng) | Base (Train) | Base (Val) | Base (Test) |
|---|---|---|---|---|---|---|---|
| Coffee Daily | 5648 | 3946 | 235/558 | 474/1130 | 29.4% | 34.0% | **37.8%** |
| Coffee Weekly | 1167 | 815 | 50/116 | 109/234 | 25.3% | 34.0% | **34.9%** |
| Corn Daily | 5655 | 3951 | 350/559 | 695/1131 | 25.0% | 36.9% | **17.5%** |
| Corn Weekly | 1167 | 815 | 74/116 | 154/234 | 32.5% | 44.6% | **22.1%** |

---

## 2. Kết Quả Mô Hình

### Coffee Daily

| Model | Train AUC | Val AUC | Test AUC | Test PR-AUC | Test F1 |
|---|---|---|---|---|---|
| LightGBM | 0.7522 (gap=0.37⚠️) | 0.3825 | **0.5636** | 0.4181 | 0.5482 |
| LSTM | 0.5985 | 0.5098 | **0.5266** | 0.4889 | 0.5223 |
| TCN | 0.6003 | 0.5732 | **0.4551** | 0.3474 | 0.5486 |
| RF | 0.9186 (gap=0.56⚠️) | 0.3580 | **0.4933** | 0.3938 | 0.5188 |

### Coffee Weekly

| Model | Train AUC | Val AUC | Test AUC | Test PR-AUC | Test F1 |
|---|---|---|---|---|---|
| LightGBM | 0.5466 | 0.4982 | **0.4754** | 0.3347 | 0.5170 |
| LSTM | 0.5654 | 0.6004 | **0.3967** | 0.2914 | 0.4202 |
| TCN | 0.5340 | 0.5978 | **0.5833** | 0.4190 | 0.4771 |
| RF | 0.8508 (gap=0.49⚠️) | 0.3636 | **0.4874** | 0.3573 | 0.5185 |

### Corn Daily

| Model | Train AUC | Val AUC | Test AUC | Test PR-AUC | Test F1 |
|---|---|---|---|---|---|
| LightGBM | 0.8794 (gap=0.38⚠️) | 0.5032 | **0.4944** | 0.1760 | 0.2987 |
| LSTM | 0.6585 | 0.6061 | **0.5388** | 0.1947 | 0.2831 |
| TCN | 0.6924 (gap=0.17⚠️) | 0.5237 | **0.6122** | 0.2677 | 0.2980 |
| RF | 0.9083 (gap=0.37⚠️) | 0.5422 | **0.5427** | 0.2287 | 0.2880 |

### Corn Weekly

| Model | Train AUC | Val AUC | Test AUC | Test PR-AUC | Test F1 |
|---|---|---|---|---|---|
| LightGBM | 0.7262 | 0.6127 | **0.6303** | 0.3219 | 0.3617 |
| LSTM | 0.6142 | 0.6563 | **0.6488** | 0.3041 | 0.2963 |
| TCN | 0.6757 | 0.6884 | **0.6557** | 0.4354 | 0.3514 |
| RF | 0.8365 (gap=0.25⚠️) | 0.5854 | **0.5865** | 0.3198 | 0.3687 |

---

## 3. Backtesting

| Dataset | Model | Sharpe | MDD | Win Rate | Return | BH Return |
|---|---|---|---|---|---|---|
| Coffee Daily | lgbm | 0.721 | -0.372 | 0.557 | +102.5% | +102.5% |
| Coffee Daily | rf | 0.561 | -0.372 | 0.544 | +70.2% | +102.5% |
| Coffee Daily | tcn | 0.492 | -0.354 | 0.540 | +54.9% | +54.9% |
| Coffee Daily | stack | 0.492 | -0.354 | 0.540 | +54.9% | +54.9% |
| Coffee Daily | lstm | 0.344 | -0.351 | 0.533 | +34.9% | +54.9% |
| Coffee Weekly | tcn | 0.754 | -0.257 | 0.603 | +112.8% | +95.4% |
| Coffee Weekly | rf | 0.742 | -0.278 | 0.577 | +127.3% | +102.3% |
| Coffee Weekly | stack | 0.637 | -0.263 | 0.564 | +88.6% | +95.4% |
| Coffee Weekly | lgbm | 0.597 | -0.345 | 0.560 | +102.3% | +102.3% |
| Coffee Weekly | lstm | 0.164 | -0.300 | 0.561 | +26.4% | +90.2% |
| Corn Daily | stack | -0.651 | -0.297 | 0.468 | -17.1% | -41.8% |
| Corn Daily | rf | -0.755 | -0.400 | 0.473 | -25.1% | -37.8% |
| Corn Daily | lstm | -0.773 | -0.293 | 0.391 | -24.4% | -29.1% |
| Corn Daily | lgbm | -0.850 | -0.505 | 0.444 | -37.8% | -37.8% |
| Corn Daily | tcn | -1.040 | -0.502 | 0.456 | -39.6% | -41.8% |
| Corn Weekly | tcn | -0.287 | -0.139 | 0.575 | +3.9% | -44.3% |
| Corn Weekly | stack | -0.330 | -0.243 | 0.508 | -0.9% | -41.9% |
| Corn Weekly | lstm | -0.379 | -0.062 | 0.591 | +7.7% | -41.9% |
| Corn Weekly | lgbm | -1.039 | -0.539 | 0.429 | -45.0% | -45.0% |
| Corn Weekly | rf | -1.053 | -0.541 | 0.428 | -45.2% | -45.0% |

---

## 4. Chẩn đoán & Cảnh báo

- **Coffee Daily / LGBM**: Overfit gap = 0.370 (train=0.752, val=0.382)
- **Coffee Daily / RF**: Overfit gap = 0.561 (train=0.919, val=0.358)
- **Coffee Weekly / RF**: Overfit gap = 0.487 (train=0.851, val=0.364)
- **Corn Daily / LGBM**: Overfit gap = 0.376 (train=0.879, val=0.503)
- **Corn Daily / TCN**: Overfit gap = 0.169 (train=0.692, val=0.524)
- **Corn Daily / RF**: Overfit gap = 0.366 (train=0.908, val=0.542)
- **Corn Weekly / RF**: Overfit gap = 0.251 (train=0.836, val=0.585)

---

## 5. Kết Luận

*(Cập nhật thủ công sau khi xem xét kết quả backtesting)*

| Metric | Khuyến nghị |
|--------|-------------|
| Target mode tốt nhất | TBD — so sánh Sharpe: binary vs soft vs regression |
| Model tốt nhất | TBD — xem Test AUC + Sharpe |
| Corn Weekly | Threshold 1.5% → kiểm tra base rate val/test > 5% |

## 6. Forward Test 2026

Threshold tune trên val, không tune lại. CI 95% của AUC: block bootstrap (khối ~1 tháng).
LightGBM daily dùng walk-forward: có thể cập nhật bằng các dòng 2026 đã qua, với embargo. Forward 2026 của mô hình này không phải holdout với mô hình cố định.

| Dataset | Model | Giai đoạn | n | Base | AUC | 95% CI | Strategy | B&H |
|---|---|---|---|---|---|---|---|---|
| Coffee Daily | lgbm | test_pre_2026 | 388 | 39.4% | 0.561 | [0.41, 0.70] | +130.6% | +130.6% |
| Coffee Daily | lgbm | forward_2026 | 86 | 30.2% | 0.748 | [0.58, 0.83] | -9.9% | -9.9% |
| Coffee Daily | rf | test_pre_2026 | 388 | 39.4% | 0.461 | [0.33, 0.60] | +118.2% | +130.6% |
| Coffee Daily | rf | forward_2026 | 86 | 30.2% | 0.591 | [0.29, 0.89] | -9.9% | -9.9% |
| Coffee Daily | lstm | test_pre_2026 | 377 | 39.5% | 0.528 | [0.40, 0.67] | +81.1% | +108.0% |
| Coffee Daily | lstm | forward_2026 | 86 | 30.2% | 0.499 | [0.22, 0.84] | -15.3% | -9.9% |
| Coffee Daily | tcn | test_pre_2026 | 377 | 39.5% | 0.440 | [0.34, 0.54] | +108.0% | +108.0% |
| Coffee Daily | tcn | forward_2026 | 86 | 30.2% | 0.504 | [0.30, 0.71] | -9.9% | -9.9% |
| Coffee Daily | stack | test_pre_2026 | 377 | 39.5% | 0.442 | [0.35, 0.54] | +108.0% | +108.0% |
| Coffee Daily | stack | forward_2026 | 86 | 30.2% | 0.501 | [0.30, 0.69] | -9.9% | -9.9% |
| Coffee Weekly | lgbm | test_pre_2026 | 89 | 38.2% | 0.448 | [0.35, 0.55] | +142.1% | +142.1% |
| Coffee Weekly | lgbm | forward_2026 | 20 | 20.0% | 0.578 | [0.21, 0.83] | -16.4% | -16.4% |
| Coffee Weekly | rf | test_pre_2026 | 89 | 38.2% | 0.461 | [0.33, 0.59] | +130.7% | +142.1% |
| Coffee Weekly | rf | forward_2026 | 20 | 20.0% | 0.562 | [0.26, 0.89] | -1.5% | -16.4% |
| Coffee Weekly | lstm | test_pre_2026 | 88 | 37.5% | 0.388 | [0.27, 0.51] | +51.2% | +127.6% |
| Coffee Weekly | lstm | forward_2026 | 20 | 20.0% | 0.703 | [0.55, 0.99] | -16.4% | -16.4% |
| Coffee Weekly | tcn | test_pre_2026 | 86 | 37.2% | 0.598 | [0.45, 0.72] | +139.5% | +133.9% |
| Coffee Weekly | tcn | forward_2026 | 20 | 20.0% | 0.469 | [0.19, 0.89] | -11.2% | -16.4% |
| Coffee Weekly | stack | test_pre_2026 | 86 | 37.2% | 0.598 | [0.45, 0.72] | +110.2% | +133.9% |
| Coffee Weekly | stack | forward_2026 | 20 | 20.0% | 0.469 | [0.19, 0.89] | -10.2% | -16.4% |
| Corn Daily | lgbm | test_pre_2026 | 569 | 18.1% | 0.472 | [0.35, 0.59] | -25.2% | -25.2% |
| Corn Daily | lgbm | forward_2026 | 126 | 15.1% | 0.402 | [0.26, 0.69] | -15.4% | -15.4% |
| Corn Daily | rf | test_pre_2026 | 569 | 18.1% | 0.551 | [0.43, 0.66] | -19.3% | -25.2% |
| Corn Daily | rf | forward_2026 | 126 | 15.1% | 0.530 | [0.34, 0.77] | -4.5% | -15.4% |
| Corn Daily | lstm | test_pre_2026 | 569 | 18.1% | 0.549 | [0.42, 0.66] | -15.5% | -19.7% |
| Corn Daily | lstm | forward_2026 | 126 | 15.1% | 0.567 | [0.29, 0.77] | -13.5% | -15.4% |
| Corn Daily | tcn | test_pre_2026 | 558 | 18.1% | 0.620 | [0.52, 0.72] | -19.1% | -22.0% |
| Corn Daily | tcn | forward_2026 | 126 | 15.1% | 0.566 | [0.38, 0.80] | -15.4% | -15.4% |
| Corn Daily | stack | test_pre_2026 | 558 | 18.1% | 0.521 | [0.40, 0.64] | +0.1% | -22.0% |
| Corn Daily | stack | forward_2026 | 126 | 15.1% | 0.560 | [0.29, 0.76] | -16.4% | -15.4% |
| Corn Weekly | lgbm | test_pre_2026 | 126 | 23.8% | 0.622 | [0.51, 0.73] | -26.6% | -26.6% |
| Corn Weekly | lgbm | forward_2026 | 28 | 14.3% | 0.656 | [0.44, 0.90] | -25.0% | -25.0% |
| Corn Weekly | rf | test_pre_2026 | 126 | 23.8% | 0.622 | [0.51, 0.73] | -26.9% | -26.6% |
| Corn Weekly | rf | forward_2026 | 28 | 14.3% | 0.427 | [0.19, 0.67] | -25.0% | -25.0% |
| Corn Weekly | lstm | test_pre_2026 | 121 | 23.1% | 0.644 | [0.52, 0.76] | +7.7% | -22.5% |
| Corn Weekly | lstm | forward_2026 | 28 | 14.3% | 0.573 | [0.26, 0.86] | +0.0% | -25.0% |
| Corn Weekly | tcn | test_pre_2026 | 125 | 24.0% | 0.666 | [0.54, 0.77] | +3.3% | -25.8% |
| Corn Weekly | tcn | forward_2026 | 28 | 14.3% | 0.542 | [0.26, 0.81] | +0.5% | -25.0% |
| Corn Weekly | stack | test_pre_2026 | 121 | 23.1% | 0.672 | [0.53, 0.79] | -2.7% | -22.5% |
| Corn Weekly | stack | forward_2026 | 28 | 14.3% | 0.594 | [0.29, 0.86] | +1.8% | -25.0% |

**2/20** cặp (dataset, model) có cận dưới CI của AUC 2026 > 0.5.
