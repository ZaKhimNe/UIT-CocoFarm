# BÁO CÁO PHÂN TÍCH THỐNG KÊ — GIÁ HỢP ĐỒNG TƯƠNG LAI CÀ PHÊ VÀ NGÔ (2004–2026)

*Phần Nhiệm vụ 1–3 của đồ án môn Phân tích dữ liệu. Dữ liệu: Kaggle `zakhim/coffee-and-corn-futures-multi-source-dataset`;
mã nguồn: GitHub `ZaKhimNe/UIT-CocoFarm` (commit `b59f8b2`). Toàn bộ số liệu trong báo cáo được sinh tự động bởi
`phan-tich-du-lieu/thong_ke/build_report.py` từ output của các notebook `01`–`09`; bảng/hình được tham chiếu theo tên file
trong `phan-tich-du-lieu/thong_ke/outputs/`.*

---

## 1. Mục tiêu nghiên cứu

### 1.1. Mục tiêu tổng quát

Mô tả và kiểm định thống kê đặc điểm biến động giá hợp đồng tương lai cà phê Arabica (KC=F) và ngô (ZC=F) giai đoạn 2004–2026:
so sánh lợi suất và độ lớn biến động giữa hai mặt hàng, giữa các giai đoạn mùa vụ, chế độ biến động thị trường và điều kiện khí hậu;
lượng hóa mối liên hệ thống kê (không suy ra nhân quả) giữa các nhóm yếu tố thị trường, thời tiết, vĩ mô, vị thế giao dịch và khí hậu
với lợi suất và biến động của tuần kế tiếp, có kiểm soát phụ thuộc thời gian và kiểm định nhiều giả thuyết.

### 1.2. Mục tiêu cụ thể và câu hỏi nghiên cứu

**Bảng 1.** Mục tiêu – câu hỏi – biến – phương pháp – đầu ra (`02_muc_tieu_cau_hoi.csv`).

| ID   | Mục tiêu                                                                                 | Câu hỏi nghiên cứu                                                                                                                                                         | Biến                                                                             | Phương pháp                                                                                                                             | Đầu ra                                                 |
|:-----|:-----------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------|
| MT1  | Mô tả và so sánh phân phối lợi suất tuần, độ lớn biến động của cà phê và ngô (2004–2026) | CH1 (mô tả): Lợi suất tuần của hai mặt hàng khác nhau thế nào về trung bình, độ phân tán, độ lệch, đuôi, mức tụ cụm và theo thời kỳ?                                       | r, |r|, volatility_20d (weekly; daily để đối chiếu)                              | Thống kê mô tả; CI trung bình HAC; tỷ số độ lệch chuẩn với CI block bootstrap; ACF                                                      | Bảng 02_mo_ta_*; H03–H05                               |
| MT2  | So sánh lợi suất và biến động giữa các giai đoạn mùa vụ                                  | CH2a (so sánh nhóm, kiểm định): r và |r| tuần kế tiếp có khác nhau giữa các giai đoạn mùa vụ không?                                                                        | season (cal_is_*), r, |r|                                                        | Mô tả theo nhóm + CI block bootstrap; Welch ANOVA, Kruskal–Wallis, hồi quy biến giả HAC (NB05)                                          | Bảng 02_nhom_season; H06; ANOVA A1                     |
| MT3  | Đánh giá tính tụ cụm của biến động qua chế độ biến động hiện tại                         | CH2b (so sánh nhóm, liên hệ): |r| và tỷ lệ tăng mạnh của tuần kế tiếp có khác nhau theo chế độ biến động tại t không? Có tương tác với mùa vụ không?                       | vol_regime (tercile mở rộng của volatility_20d), |r|, target_binary              | So sánh nhóm; Chi-square + Cramér's V; two-way ANOVA (season × vol_regime) với HAC (NB05)                                               | Bảng 02_nhom_vol_regime; H07; ANOVA A3                 |
| MT4  | So sánh theo điều kiện khí hậu (ENSO) và độ ẩm vùng trồng                                | CH2c (so sánh nhóm, kiểm định): r và |r| có khác nhau giữa pha ENSO (La Niña/Trung tính/El Niño) và giữa điều kiện khô/bình thường/ẩm không?                               | enso_phase (ONI ±0,5), moisture (tercile mở rộng water_balance_anom_90d), r, |r| | So sánh nhóm; Welch ANOVA/Kruskal–Wallis + HAC + bootstrap (NB05)                                                                       | Bảng 02_nhom_enso, 02_nhom_moisture; H08–H09; ANOVA A2 |
| MT5  | Lượng hóa liên hệ hai biến và nhiều biến giữa các yếu tố tại t với r, |r| tuần kế tiếp   | CH3 (liên hệ): Biến nào có liên hệ thống kê với r và |r| sau hiệu chỉnh FDR và HAC? Liên hệ có ổn định theo thời kỳ và còn tồn tại khi kiểm soát các nhóm biến khác không? | 19 biến chọn lọc thuộc 6 nhóm (pc.SELECTED_X)                                    | Spearman + hồi quy HAC, BH-FDR, ổn định theo 2 nửa mẫu, CCF; hồi quy đa biến HAC, VIF, Wald theo nhóm, R² ngoài mẫu, PCA khối thời tiết | Bảng 03_*, 04_*; H10–H15                               |
| MT6  | Dự báo độ lớn biến động |r| tuần kế tiếp và so sánh với mô hình chuẩn                    | CH4 (dự báo): Có dự báo |r| tuần kế tiếp tốt hơn đường trung bình và naive không? Mô hình dựa vào biến nào?                                                                | 19 biến chọn lọc + biến giả mùa vụ; trọng số tuần rủi ro w                       | Hồi quy tuyến tính, LSTM, bản có trọng số và shrinkage; MAE, RMSE, R² ngoài mẫu, R²_w; permutation importance (NB07, NB09)              | Bảng 07_*, 09_*; H19–H20                               |

**Bảng 2.** Giả thuyết/kỳ vọng ban đầu (đặt **trước** khi xem kết quả kiểm định).

| ID   | Giả thuyết / kỳ vọng                                                                                                             |
|:-----|:---------------------------------------------------------------------------------------------------------------------------------|
| MT1  | Trung bình ≈ 0; đuôi dày; biến động tụ cụm; cà phê biến động hơn ngô                                                             |
| MT2  | H2a: trung bình r không khác (lịch mùa vụ đã biết trước); H2b: |r| khác, cao hơn ở giai đoạn rủi ro thời tiết (ngô: thụ phấn T7) |
| MT3  | H3: |r| tăng dần theo chế độ Thấp → Cao; tỷ lệ tăng mạnh (r > ngưỡng) cao hơn khi biến động cao                                  |
| MT4  | Kỳ vọng yếu; nếu có, thể hiện ở |r| hơn là r                                                                                     |
| MT5  | H5a: liên hệ với r yếu (|ρ| < 0,1) và không ổn định; H5b: |r| liên hệ rõ với biến động quá khứ và VIX                            |
| MT6  | Kỳ vọng: cải thiện nhỏ nếu có, vì |r| có cấu trúc nhưng nhiễu lớn                                                                |

Các câu hỏi được đánh số như báo cáo Word: CH1 là câu hỏi mô tả; CH2 (gồm CH2a mùa vụ, CH2b chế độ biến động, CH2c ENSO và độ ẩm)
là câu hỏi so sánh nhóm và kiểm định giả thuyết; CH3 là câu hỏi liên hệ giữa các biến; CH4 là câu hỏi dự báo |r| (mục 8).

### 1.3. Phạm vi và giới hạn

- **Đối tượng:** cả cà phê và ngô, phân tích riêng từng mặt hàng (lịch nông vụ, vùng thời tiết, ngưỡng nhãn khác nhau).
- **Tần suất:** *weekly là mẫu kiểm định chính.* Lợi suất 1 tuần của các tuần liền kề gần như không tự tương quan
  (ACF bậc 1: cà phê 0,02, ngô -0,01). Trên daily, biến kết quả là lợi suất 7 phiên nên các dòng liền kề dùng chung
  6/7 cửa sổ (ACF bậc 1: cà phê 0,85, ngô 0,86); daily chỉ dùng để kiểm tra độ nhạy, với sai số chuẩn HAC.
  Daily và weekly có cùng nguồn nên **không** được xem là hai bằng chứng độc lập.
- **Loại phân tích:** mô tả, so sánh nhóm và kiểm định giả thuyết trên dữ liệu quan sát. Kết luận có thể rút ra là **khác biệt/liên hệ
  thống kê trong mẫu**; không thể rút ra **nhân quả** hay **lợi nhuận giao dịch**.
- **Biến:** chỉ biến có tại thời điểm t (theo `dataset/src/integration/feature_policy.py`) được dùng làm biến giải thích hoặc biến chia nhóm.
  `return_future`, `target_*` (tính từ giá t+h) chỉ là biến kết quả; `eval_exclude` (nhìn vào cửa sổ [t, t+h]) chỉ dùng để lọc mẫu trong
  phân tích độ nhạy.

---

## 2. Dữ liệu và phương pháp

### 2.1. Nguồn và kiểm tra dữ liệu (Audit)

Dữ liệu là 4 bảng tích hợp tải từ Kaggle, đặt tại `dataset/data/processed/` đúng như README quy định. Mã băm SHA-256 của từng file
được lưu trong `outputs/version_info.json` <điền số Version>.

**Bảng 3.** Kiểm tra cơ bản và đối chiếu README (`01_kiem_tra_co_ban.csv`).

| Dataset       | Số dòng   | Số cột   | Biến giải thích   | Từ         | Đến        | NaN   | Dòng trùng   | Khoảng trống max (ngày)   | Khớp README   |
|:--------------|:----------|:---------|:------------------|:-----------|:-----------|:------|:-------------|:--------------------------|:--------------|
| coffee_daily  | 5648      | 159      | 117               | 2004-04-30 | 2026-10-21 | 0     | 0            | 5                         | True          |
| coffee_weekly | 1167      | 142      | 101               | 2004-06-21 | 2026-10-26 | 0     | 0            | 7                         | True          |
| corn_daily    | 5655      | 163      | 121               | 2004-04-30 | 2026-10-21 | 0     | 0            | 5                         | True          |
| corn_weekly   | 1167      | 146      | 105               | 2004-06-21 | 2026-10-26 | 0     | 0            | 7                         | True          |

Kiểm chứng công thức biến mục tiêu (`01_kiem_chung_bien_muc_tieu.csv`): `return_future` tính lại từ `Close_rolladj[t+h]/Close_rolladj[t] − 1`
trùng với giá trị trong file tới sai số máy (< 10⁻¹⁵); `target_binary` đúng bằng `return_future > ngưỡng` (2,5%; ngô weekly 1,5%).
Chuỗi `Close_rolladj` được khử roll theo kiểu nhân: ở ngày không roll, lợi suất của nó trùng lợi suất giá giao dịch, nên chỉ dùng
lợi suất chứ không dùng mức giá của chuỗi này.

**Bảng 4.** Vai trò các biến theo `feature_policy.py` (`01_tom_tat_vai_tro_nhom.csv`).

| Vai trò biến                               | coffee_daily   | coffee_weekly   | corn_daily   | corn_weekly   |
|:-------------------------------------------|:---------------|:----------------|:-------------|:--------------|
| Biến giải thích (có tại t)                 | 117            | 101             | 121          | 105           |
| Chẩn đoán dữ liệu                          | 1              | 1               | 1            | 1             |
| Chỉ dùng lọc mẫu đánh giá (nhìn tương lai) | 1              | 1               | 1            | 1             |
| Mục tiêu / tương lai (không dùng làm X)    | 9              | 9               | 9            | 9             |
| Mức giá không dừng (tham chiếu)            | 30             | 29              | 30           | 29            |
| Thời gian                                  | 1              | 1               | 1            | 1             |

**Bảng 5.** Biến giải thích theo nhóm (weekly).

| Nhóm biến giải thích                | Cà phê weekly   | Ngô weekly   |
|:------------------------------------|:----------------|:-------------|
| Khí hậu (ENSO)                      | 2               | 2            |
| Liên thị trường                     | 10              | 11           |
| Lịch mùa vụ / hợp đồng              | 11              | 13           |
| Thị trường (giá/khối lượng/chỉ báo) | 32              | 32           |
| Thời tiết                           | 23              | 24           |
| Vĩ mô / tỷ giá / VIX                | 16              | 16           |
| Vị thế (CFTC COT)                   | 7               | 7            |

Các phát hiện audit quan trọng ảnh hưởng tới phương pháp (bảng đầy đủ: `01_bang_audit.csv`):

1. **Phụ thuộc thời gian** (Hình 1): lợi suất daily chồng lấn; độ lớn biến động |r| tụ cụm cả ở weekly
   (ACF bậc 1 của |r|: cà phê 0,09, ngô 0,16).
2. **`eval_exclude` lệch theo tháng** (Hình 2): tỷ lệ dòng bị loại là 0% ở tháng 1 và tháng 10 nhưng 27–74% ở các tháng khác.
   Nếu dùng mẫu đã lọc làm mẫu chính, so sánh theo mùa vụ sẽ bị lệch; vì vậy mẫu đầy đủ là mẫu chính, mẫu đã lọc là độ nhạy.
3. **Biến vĩ mô trên daily** chỉ đổi giá trị khoảng 1/5 (USD/BRL, VIX, COT) hoặc 1/20 (CPI, ENSO) số dòng (forward-fill từ nguồn
   tuần/tháng) (`01_tan_suat_cap_nhat_bien.csv`).
4. **Đuôi dày**: lợi suất có kurtosis dư > 0, Jarque–Bera bác bỏ chuẩn (`01_phan_phoi_loi_suat.csv`). Ngoại lai là biến động có thật nên
   **không bị loại**; dùng song song thống kê bền vững.
5. **Tính point-in-time:** COT, ENSO, CPI và giá liên thị trường được gắn theo ngày khả dụng trong pipeline; thời tiết là dữ liệu
   reanalysis (có hiệu chỉnh hồi tố) và là trung bình 5 vùng trồng.

![Hình 1](../thong_ke/outputs/figures/H01_tu_tuong_quan.png)
![Hình 2](../thong_ke/outputs/figures/H02_eval_exclude_theo_thang.png)

### 2.2. Quy trình phân tích

| Bước | Notebook | Nội dung |
|---|---|---|
| 1 | `01_audit_du_lieu` | Phiên bản, chất lượng, công thức nhãn, vai trò biến, tự tương quan, tính dừng (ADF + KPSS) |
| 2 | `02_muc_tieu_va_so_sanh_nhom` | Mục tiêu; mô tả MT1; 5 cách gom nhóm; thống kê nhóm + CI block bootstrap; χ² + logit-HAC |
| 3 | `03_phan_tich_hai_bien` | Spearman/Pearson + hồi quy HAC, BH-FDR, ổn định 2 nửa mẫu, độ nhạy daily/lọc, CCF, quan hệ đồng thời |
| 4 | `04_phan_tich_nhieu_bien` | Tương quan, VIF, OLS-HAC đa biến, Wald theo nhóm biến, R² ngoài mẫu, FE tháng, tương tác, ổn định hệ số, PCA thời tiết |
| 5 | `05_anova` | A1–A3: F cổ điển, Welch, Kruskal–Wallis, **biến giả + HAC (chính)**, block bootstrap, Games–Howell, độ nhạy, phân tích theo đợt ENSO |
| 6 | `06_findings_log_va_kiem_toan` | Findings Log hợp nhất, kiểm tra tự động, kiểm toán chất lượng, ma trận hoàn thành |

**Biến kết quả.** r = lợi suất (%) của giá USD đã khử roll trong tuần sau t; |r| = độ lớn biến động tuần sau t. Dùng |r| giúp tách
câu hỏi "giá đi hướng nào" (r) khỏi câu hỏi "giá dao động mạnh cỡ nào" (|r|).

**Xử lý phụ thuộc thời gian.** Sai số chuẩn HAC Newey–West với số lag = max(⌊4(n/100)^(2/9)⌋, 2h) (weekly: 6; daily: 14); block
bootstrap dạng vòng với khối max(n^(1/3), 2h) (weekly: 10 tuần), kèm khối 26 và 52 tuần cho ENSO.
**Đa kiểm định.** Benjamini–Hochberg (FDR 5%) trong từng họ kiểm định. Mức ý nghĩa α = 0,05.

---

## 3. Gom nhóm và so sánh nhóm

### 3.1. MT1 — Đặc điểm lợi suất của hai mặt hàng

**Bảng 6.** Thống kê mô tả r và |r| tuần kế tiếp (`02_mo_ta_loi_suat_tuan.csv`).

| Mặt hàng   | Biến    | n    | TB    | CI95 thấp (HAC)   | CI95 cao (HAC)   | SD    | Trung vị   | IQR   | Độ lệch   | Kurtosis dư   |
|:-----------|:--------|:-----|:------|:------------------|:-----------------|:------|:-----------|:------|:----------|:--------------|
| Cà phê     | r (%)   | 1167 | 0,130 | -0,123            | 0,383            | 4,595 | -0,055     | 5,655 | 0,537     | 2,335         |
| Cà phê     | |r| (%) | 1167 | 3,514 | 3,321             | 3,707            | 2,961 | 2,843      | 3,563 | 2,018     | 8,243         |
| Ngô        | r (%)   | 1167 | 0,022 | -0,195            | 0,238            | 3,743 | 0,043      | 4,231 | 0,091     | 1,966         |
| Ngô        | |r| (%) | 1167 | 2,769 | 2,581             | 2,958            | 2,517 | 2,122      | 2,840 | 1,809     | 4,563         |

- Trung bình r tuần không khác 0 ở cả hai mặt hàng: cà phê 0,130% (CI95 HAC [-0,123; 0,383]), ngô 0,022% ([-0,195; 0,238]).
- Cà phê biến động hơn ngô: sd r tuần 4,59% so với 3,74%, tỷ số 1,23 (CI95 block bootstrap [1,10; 1,38]).
- Đuôi dày hơn chuẩn: kurtosis dư cà phê 2,33, ngô 1,97; độ lệch cà phê 0,54 (lệch phải), ngô 0,09.
- Biến động năm hóa thay đổi mạnh theo năm: cà phê thấp nhất 22,3% (năm 2007), cao nhất 47,3% (năm 2014); ngô thấp nhất 17,1% (năm 2024), cao nhất 43,8% (năm 2008) (Hình 5).

![Hình 3](../thong_ke/outputs/figures/H03_gia_va_bien_dong.png)
![Hình 4](../thong_ke/outputs/figures/H04_phan_phoi_loi_suat.png)
![Hình 5](../thong_ke/outputs/figures/H05_bien_dong_theo_nam.png)

### 3.2. Thiết kế nhóm

| Cách gom | Biến | Quy tắc (chỉ dùng thông tin ≤ t) | Cơ sở |
|---|---|---|---|
| Mùa vụ | `cal_is_*` | Cà phê: Thu hoạch T5–T8, Ra hoa T9–T11, Ngoài vụ. Ngô: Gieo trồng T4–T5, Thụ phấn T7, Thu hoạch T9–T11, Ngoài vụ | Lịch nông vụ trong `dataset/config/coordinates.json`, biết trước |
| Chế độ biến động | `volatility_20d` | Tercile theo **hạng phần trăm mở rộng** (so với toàn bộ quá khứ; tối thiểu 52 tuần) | Không dùng ngưỡng tính trên toàn mẫu (sẽ nhìn tương lai) |
| Pha ENSO | `enso_oni` | ONI ≥ +0,5 El Niño; ≤ −0,5 La Niña; còn lại Trung tính | Ngưỡng chuẩn NOAA; ONI đã gắn ngày khả dụng |
| Độ ẩm | `water_balance_anom_90d` | Tercile mở rộng: Khô / Bình thường / Ẩm | Dị thường cân bằng nước so với khí hậu nền |
| Thời kỳ | năm | 2004–2010 / 2011–2017 / 2018–2026 | Kiểm tra ổn định |

Kiểm tra tự động (`06_kiem_tra_tu_dong.csv`) xác nhận nhóm chế độ biến động và độ ẩm của mỗi tuần **không đổi** khi bỏ dữ liệu sau
tuần đó, tức không nhìn tương lai. Độ nhạy của ngưỡng được kiểm tra bằng tercile cố định tính trên 70% đầu mẫu và ENSO ±1,0
(`02_nhom_do_nhay_nguong.csv`). **Không dùng phân cụm (clustering):** các nhóm theo quy tắc đã mang ý nghĩa nông học/thị trường rõ ràng,
còn cụm thuật toán khó diễn giải và không trả lời thêm câu hỏi nào.

**Bảng 7.** Kích thước nhóm (weekly) (`02_kich_thuoc_nhom.csv`).

| Cách gom   | Nhóm                      | Cà phê   | Ngô   |
|:-----------|:--------------------------|:---------|:------|
| enso_phase | El Niño                   | 308      | 308   |
| enso_phase | La Niña                   | 322      | 322   |
| enso_phase | Trung tính                | 537      | 537   |
| moisture   | Bình thường               | 320      | 383   |
| moisture   | Khô                       | 504      | 358   |
| moisture   | Ẩm                        | 292      | 375   |
| season     | Gieo trồng (T4–T5)        | —        | 211   |
| season     | Ngoài vụ (T12–T3, T6, T8) | —        | 522   |
| season     | Ngoài vụ (T12–T4)         | 456      | —     |
| season     | Ra hoa (T9–T11)           | 294      | —     |
| season     | Thu hoạch (T5–T8)         | 417      | —     |
| season     | Thu hoạch (T9–T11)        | —        | 313   |
| season     | Thụ phấn (T7)             | —        | 121   |
| vol_regime | Cao                       | 392      | 292   |
| vol_regime | Thấp                      | 372      | 484   |
| vol_regime | Trung bình                | 352      | 340   |

51 tuần đầu không được xếp vào nhóm tercile mở rộng (chưa đủ lịch sử). Nhóm nhỏ nhất là "Thụ phấn (T7)" của ngô.

### 3.3. Kết quả so sánh nhóm

Trung bình mỗi nhóm có CI95 block bootstrap (khối 10 tuần, B = 2.000). Chênh lệch được so với nhóm đầu tiên trong bảng.

**Bảng 8.** |r| theo mùa vụ (`02_nhom_season.csv`).

| Mặt hàng   | Nhóm                      | n   | TB   | CI95 thấp   | CI95 cao   | Trung vị   | SD   | Chênh vs nhóm đầu   | Chênh CI thấp   | Chênh CI cao   |
|:-----------|:--------------------------|:----|:-----|:------------|:-----------|:-----------|:-----|:--------------------|:----------------|:---------------|
| Cà phê     | Ngoài vụ (T12–T4)         | 456 | 3,30 | 2,98        | 3,65       | 2,44       | 2,97 | 0,00                | —               | —              |
| Cà phê     | Ra hoa (T9–T11)           | 294 | 3,76 | 3,44        | 4,06       | 3,16       | 2,77 | 0,46                | -0,01           | 0,90           |
| Cà phê     | Thu hoạch (T5–T8)         | 417 | 3,58 | 3,27        | 3,94       | 2,99       | 3,07 | 0,28                | -0,19           | 0,78           |
| Ngô        | Ngoài vụ (T12–T3, T6, T8) | 522 | 2,74 | 2,48        | 3,03       | 2,06       | 2,52 | 0,00                | —               | —              |
| Ngô        | Gieo trồng (T4–T5)        | 211 | 2,78 | 2,44        | 3,12       | 2,21       | 2,26 | 0,03                | -0,38           | 0,45           |
| Ngô        | Thụ phấn (T7)             | 121 | 3,55 | 2,93        | 4,26       | 2,51       | 3,15 | 0,80                | 0,14            | 1,50           |
| Ngô        | Thu hoạch (T9–T11)        | 313 | 2,51 | 2,15        | 2,89       | 2,06       | 2,35 | -0,24               | -0,65           | 0,20           |

**Bảng 9.** r theo mùa vụ.

| Mặt hàng   | Nhóm                      | n   | TB    | CI95 thấp   | CI95 cao   | Trung vị   | SD   | Chênh vs nhóm đầu   | Chênh CI thấp   | Chênh CI cao   |
|:-----------|:--------------------------|:----|:------|:------------|:-----------|:-----------|:-----|:--------------------|:----------------|:---------------|
| Cà phê     | Ngoài vụ (T12–T4)         | 456 | 0,08  | -0,31       | 0,49       | -0,11      | 4,44 | 0,00                | —               | —              |
| Cà phê     | Ra hoa (T9–T11)           | 294 | 0,19  | -0,37       | 0,76       | 0,39       | 4,67 | 0,12                | -0,57           | 0,83           |
| Cà phê     | Thu hoạch (T5–T8)         | 417 | 0,14  | -0,29       | 0,57       | -0,13      | 4,71 | 0,07                | -0,54           | 0,66           |
| Ngô        | Ngoài vụ (T12–T3, T6, T8) | 522 | 0,14  | -0,19       | 0,48       | 0,24       | 3,72 | 0,00                | —               | —              |
| Ngô        | Gieo trồng (T4–T5)        | 211 | 0,27  | -0,15       | 0,70       | -0,11      | 3,57 | 0,13                | -0,43           | 0,69           |
| Ngô        | Thụ phấn (T7)             | 121 | -0,77 | -1,57       | -0,09      | -0,63      | 4,69 | -0,91               | -1,81           | -0,16          |
| Ngô        | Thu hoạch (T9–T11)        | 313 | -0,03 | -0,53       | 0,47       | 0,06       | 3,44 | -0,17               | -0,82           | 0,43           |

![Hình 6](../thong_ke/outputs/figures/H06_mua_vu.png)

**Bảng 10.** |r| theo chế độ biến động (`02_nhom_vol_regime.csv`).

| Mặt hàng   | Nhóm       | n   | TB   | CI95 thấp   | CI95 cao   | Trung vị   | SD   | Chênh vs nhóm đầu   | Chênh CI thấp   | Chênh CI cao   |
|:-----------|:-----------|:----|:-----|:------------|:-----------|:-----------|:-----|:--------------------|:----------------|:---------------|
| Cà phê     | Thấp       | 372 | 3,12 | 2,86        | 3,41       | 2,67       | 2,40 | 0,00                | —               | —              |
| Cà phê     | Trung bình | 352 | 3,60 | 3,28        | 3,95       | 2,80       | 3,14 | 0,48                | 0,07            | 0,91           |
| Cà phê     | Cao        | 392 | 3,74 | 3,37        | 4,12       | 3,11       | 3,17 | 0,63                | 0,15            | 1,10           |
| Ngô        | Thấp       | 484 | 2,16 | 1,98        | 2,38       | 1,73       | 1,92 | 0,00                | —               | —              |
| Ngô        | Trung bình | 340 | 2,83 | 2,57        | 3,13       | 2,31       | 2,36 | 0,67                | 0,33            | 1,02           |
| Ngô        | Cao        | 292 | 3,73 | 3,32        | 4,14       | 2,75       | 3,24 | 1,57                | 1,10            | 2,03           |

![Hình 7](../thong_ke/outputs/figures/H07_che_do_bien_dong.png)

**Bảng 11.** r theo pha ENSO (`02_nhom_enso_phase.csv`).

| Mặt hàng   | Nhóm       | n   | TB    | CI95 thấp   | CI95 cao   | Trung vị   | SD   | Chênh vs nhóm đầu   | Chênh CI thấp   | Chênh CI cao   |
|:-----------|:-----------|:----|:------|:------------|:-----------|:-----------|:-----|:--------------------|:----------------|:---------------|
| Cà phê     | La Niña    | 322 | -0,04 | -0,46       | 0,40       | -0,07      | 3,93 | 0,00                | —               | —              |
| Cà phê     | Trung tính | 537 | 0,25  | -0,13       | 0,66       | 0,00       | 4,94 | 0,29                | -0,31           | 0,87           |
| Cà phê     | El Niño    | 308 | 0,10  | -0,38       | 0,59       | -0,10      | 4,62 | 0,14                | -0,50           | 0,79           |
| Ngô        | La Niña    | 322 | 0,64  | 0,25        | 1,04       | 0,80       | 3,96 | 0,00                | —               | —              |
| Ngô        | Trung tính | 537 | -0,17 | -0,51       | 0,17       | -0,20      | 3,79 | -0,80               | -1,30           | -0,29          |
| Ngô        | El Niño    | 308 | -0,29 | -0,62       | 0,04       | -0,38      | 3,34 | -0,93               | -1,44           | -0,42          |

**Bảng 12.** |r| theo pha ENSO.

| Mặt hàng   | Nhóm       | n   | TB   | CI95 thấp   | CI95 cao   | Trung vị   | SD   | Chênh vs nhóm đầu   | Chênh CI thấp   | Chênh CI cao   |
|:-----------|:-----------|:----|:-----|:------------|:-----------|:-----------|:-----|:--------------------|:----------------|:---------------|
| Cà phê     | La Niña    | 322 | 3,13 | 2,87        | 3,39       | 2,60       | 2,37 | 0,00                | —               | —              |
| Cà phê     | Trung tính | 537 | 3,68 | 3,35        | 4,03       | 2,86       | 3,31 | 0,55                | 0,11            | 0,98           |
| Cà phê     | El Niño    | 308 | 3,63 | 3,25        | 4,02       | 3,15       | 2,85 | 0,50                | 0,04            | 0,97           |
| Ngô        | La Niña    | 322 | 2,99 | 2,64        | 3,36       | 2,27       | 2,67 | 0,00                | —               | —              |
| Ngô        | Trung tính | 537 | 2,78 | 2,47        | 3,11       | 2,12       | 2,58 | -0,21               | -0,68           | 0,24           |
| Ngô        | El Niño    | 308 | 2,52 | 2,18        | 2,88       | 1,98       | 2,21 | -0,48               | -0,97           | 0,04           |

![Hình 8](../thong_ke/outputs/figures/H08_enso.png)

**Bảng 13.** |r| theo điều kiện độ ẩm (`02_nhom_moisture.csv`).

| Mặt hàng   | Nhóm        | n   | TB   | CI95 thấp   | CI95 cao   | Trung vị   | SD   | Chênh vs nhóm đầu   | Chênh CI thấp   | Chênh CI cao   |
|:-----------|:------------|:----|:-----|:------------|:-----------|:-----------|:-----|:--------------------|:----------------|:---------------|
| Cà phê     | Khô         | 504 | 3,36 | 3,05        | 3,71       | 2,57       | 2,99 | 0,00                | —               | —              |
| Cà phê     | Bình thường | 320 | 3,74 | 3,35        | 4,15       | 2,95       | 3,20 | 0,38                | -0,12           | 0,89           |
| Cà phê     | Ẩm          | 292 | 3,44 | 3,13        | 3,77       | 2,95       | 2,47 | 0,09                | -0,38           | 0,53           |
| Ngô        | Khô         | 358 | 2,65 | 2,31        | 3,02       | 1,99       | 2,50 | 0,00                | —               | —              |
| Ngô        | Bình thường | 383 | 2,71 | 2,43        | 3,04       | 2,17       | 2,44 | 0,06                | -0,38           | 0,51           |
| Ngô        | Ẩm          | 375 | 2,96 | 2,60        | 3,35       | 2,21       | 2,66 | 0,31                | -0,20           | 0,84           |

![Hình 9](../thong_ke/outputs/figures/H09_do_am.png)

**Bảng 14.** Tỷ lệ tăng mạnh (`target_binary`) theo chế độ biến động: χ², Cramér's V, logit-HAC (`02_target_theo_che_do_bien_dong.csv`).
Không so sánh mức tỷ lệ giữa hai mặt hàng vì ngưỡng nhãn khác nhau (2,5% và 1,5%).

| Mặt hàng   | Ngưỡng nhãn   | ty_le_Thấp   | ty_le_Trung bình   | ty_le_Cao   | n    | chi2    | df   | p_chi2   | cramers_v   | wald_HAC_stat   | p_logit_HAC   |
|:-----------|:--------------|:-------------|:-------------------|:------------|:-----|:--------|:-----|:---------|:------------|:----------------|:--------------|
| Cà phê     | 0,0250        | 0,2527       | 0,2642             | 0,2883      | 1116 | 1,2848  | 2    | 0,5260   | 0,0339      | 1,2310          | 0,5404        |
| Ngô        | 0,0150        | 0,2707       | 0,3647             | 0,3630      | 1116 | 10,8961 | 2    | 0,0043   | 0,0988      | 10,0072         | 0,0067        |

**Diễn giải.**
- Mùa vụ: |r| tuần kế tiếp ở giai đoạn thụ phấn (T7) 3,55% vs 2,74% (Ngoài vụ (T12–T3, T6, T8)); chênh +0,80 điểm %, CI95 [+0,14; +1,50] — CI không chứa 0. |r| ở mùa thu hoạch/đông Brazil (T5–T8) 3,58% vs 3,30% (Ngoài vụ (T12–T4)); chênh +0,28 điểm %, CI95 [-0,19; +0,78] — CI chứa 0. 1 nhóm có CI95 chênh lệch r loại trừ 0: Ngô Thụ phấn (T7) -0,91 [-1,81; -0,16]. Đây mới là so sánh từng cặp với CI; kiểm định tổng thể có hiệu chỉnh đa kiểm định nằm ở mục 7.
- Chế độ biến động: |r| tuần kế tiếp tăng theo chế độ biến động tại t. Cà phê nhóm Cao: 3,74% vs 3,12% (Thấp); chênh +0,63 điểm %, CI95 [+0,15; +1,10]. Ngô nhóm Cao: 3,73% vs 2,16% (Thấp); chênh +1,57 điểm %, CI95 [+1,10; +2,03].
- Tỷ lệ tăng mạnh: Cà phê: Cramér's V = 0,034, χ² p = 0,5260, logit-HAC p = 0,5404; Ngô: Cramér's V = 0,099, χ² p = 0,0043, logit-HAC p = 0,0067.
- ENSO: Chênh lệch có CI95 loại trừ 0: Cà phê absr_pct Trung tính +0,55 [+0,11; +0,98]; Cà phê absr_pct El Niño +0,50 [+0,04; +0,97]; Ngô r_pct Trung tính -0,80 [-1,30; -0,29]; Ngô r_pct El Niño -0,93 [-1,44; -0,42].
- Độ ẩm: Không có chênh lệch r hoặc |r| giữa nhóm độ ẩm với CI95 loại trừ 0.

---

## 4. Nhật ký phát hiện (Findings Log)

Findings Log đầy đủ gồm 39 phát hiện, có các cột: câu hỏi, biến/nhóm, phát hiện (số liệu điền tự động), bằng chứng (file),
hỗ trợ thống kê, loại (mô tả / đã kiểm định / độ nhạy), độ tin cậy, hạn chế, bước tiếp theo, dữ liệu và cỡ mẫu. File:
`outputs/findings_log.csv` và `outputs/findings_log.md`.

**Bảng 15.** Danh mục phát hiện (rút gọn).

| ID   | Câu hỏi   | Biến / nhóm                                        | Loại                                 | Độ tin cậy                                     |
|:-----|:----------|:---------------------------------------------------|:-------------------------------------|:-----------------------------------------------|
| F01  | CH1       | r tuần, cà phê vs ngô                              | Đã kiểm định (CI)                    | Cao                                            |
| F02  | CH1       | Độ lệch chuẩn r tuần                               | Đã kiểm định (CI)                    | Cao                                            |
| F03  | CH1       | Hình dạng phân phối r tuần                         | Mô tả + kiểm định phân phối          | Cao                                            |
| F04  | CH1       | Biến động theo năm                                 | Mô tả                                | Trung bình                                     |
| F05  | CH2a      | Ngô: |r| theo mùa vụ                               | Mô tả có CI (kiểm định ở NB05)       | Trung bình                                     |
| F06  | CH2a      | Cà phê: |r| theo mùa vụ                            | Mô tả có CI (kiểm định ở NB05)       | Thấp                                           |
| F07  | CH2a      | r theo mùa vụ (cả hai)                             | Mô tả có CI                          | Trung bình                                     |
| F08  | CH2b      | |r| theo chế độ biến động                          | Mô tả có CI (kiểm định ở NB05)       | Cao                                            |
| F09  | CH2b      | target_binary × chế độ biến động                   | Đã kiểm định                         | Trung bình                                     |
| F10  | CH2c      | ENSO                                               | Mô tả có CI (kiểm định ở NB05)       | Thấp–trung bình                                |
| F11  | CH2c      | Độ ẩm vùng trồng                                   | Mô tả có CI                          | Thấp–trung bình                                |
| F12  | CH3       | 19 biến × r tuần kế tiếp                           | Đã kiểm định                         | Cao (đối với kết luận liên hệ yếu)             |
| F13  | CH3       | volatility_20d × |r|                               | Đã kiểm định                         | Cao                                            |
| F14  | CH3       | Các biến có liên hệ với |r| (ngoài volatility_20d) | Đã kiểm định                         | Trung bình                                     |
| F15  | CH3       | Độ nhạy daily / lọc eval_exclude                   | Phân tích độ nhạy                    | Cao                                            |
| F16  | CH3       | Thời tiết theo độ trễ 0–26 tuần                    | Mô tả (chưa hiệu chỉnh nhiều độ trễ) | Thấp                                           |
| F17  | CH3       | Quan hệ đồng thời với USD/BRL                      | Đã kiểm định (đồng thời)             | Cao                                            |
| F18  | CH3       | Đa cộng tuyến                                      | Chẩn đoán                            | Cao                                            |
| F19  | CH3       | Mô hình đa biến của r                              | Đã kiểm định                         | Cao                                            |
| F20  | CH3       | Mô hình đa biến của |r|                            | Đã kiểm định                         | Cao                                            |
| F21  | CH3       | Hai biến → đa biến                                 | Đã kiểm định                         | Trung bình–cao                                 |
| F21b | CH3       | Độ bền với biến giả tháng                          | Phân tích độ nhạy                    | Trung bình–cao                                 |
| F22  | CH3       | Tương tác vol × mùa vụ (|r|)                       | Đã kiểm định                         | Trung bình                                     |
| F23  | CH3       | PCA khối thời tiết                                 | Khám phá + độ bền                    | Trung bình                                     |
| F24  | CH2a      | A1: r tuần kế tiếp ~ season (Cà phê)               | Đã kiểm định                         | Cao (đối với kết luận không có bằng chứng)     |
| F25  | CH2a      | A1: |r| tuần kế tiếp ~ season (Cà phê)             | Đã kiểm định                         | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F26  | CH2c      | A2: r tuần kế tiếp ~ enso_phase (Cà phê)           | Đã kiểm định                         | Cao (đối với kết luận không có bằng chứng)     |
| F27  | CH2c      | A2: |r| tuần kế tiếp ~ enso_phase (Cà phê)         | Đã kiểm định                         | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F28  | CH2a      | A1: r tuần kế tiếp ~ season (Ngô)                  | Đã kiểm định                         | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F29  | CH2a      | A1: |r| tuần kế tiếp ~ season (Ngô)                | Đã kiểm định                         | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F30  | CH2c      | A2: r tuần kế tiếp ~ enso_phase (Ngô)              | Đã kiểm định                         | Cao                                            |
| F31  | CH2c      | A2: |r| tuần kế tiếp ~ enso_phase (Ngô)            | Đã kiểm định                         | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F32  | CH2b      | A3: |r| tuần kế tiếp ~ Mùa vụ (Cà phê)             | Đã kiểm định                         | Cao (đối với kết luận không có bằng chứng)     |
| F33  | CH2b      | A3: |r| tuần kế tiếp ~ Chế độ biến động (Cà phê)   | Đã kiểm định                         | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F34  | CH2b      | A3: |r| tuần kế tiếp ~ Tương tác (Cà phê)          | Đã kiểm định                         | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F35  | CH2b      | A3: |r| tuần kế tiếp ~ Mùa vụ (Ngô)                | Đã kiểm định                         | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F36  | CH2b      | A3: |r| tuần kế tiếp ~ Chế độ biến động (Ngô)      | Đã kiểm định                         | Cao                                            |
| F37  | CH2b      | A3: |r| tuần kế tiếp ~ Tương tác (Ngô)             | Đã kiểm định                         | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F38  | CH2c      | ENSO theo từng đợt (ngô, r)                        | Phân tích độ nhạy (đơn vị = đợt)     | Trung bình (ít đợt, n = 17)                    |

**Những phát hiện chính, xếp theo độ chắc chắn:**

1. **Biến động tụ cụm (ngô rõ, cà phê yếu).** Biến động tụ cụm: biến động 20 phiên tại t liên hệ dương với |r| tuần kế tiếp. Cà phê ρ = +0,079 (CI95 [+0,012; +0,140]), p_HAC = 0,0084, q_BH = 0,071, ρ nửa đầu/nửa sau = +0,072/+0,082. Ngô ρ = +0,240 (CI95 [+0,178; +0,301]), p_HAC = 5e-17, q_BH = 3,8e-15, ρ nửa đầu/nửa sau = +0,198/+0,194. Trong ANOVA hai nhân tố, hiệu ứng chính của chế độ biến động ở ngô: Bác bỏ H0 (p_HAC = 4,78e-05, q_BH = 0,00067); partial η² = 0,0548; trung bình nhóm: xem 05_a3_trung_binh_o.csv. Độ nhạy: 2/2 mẫu phụ có p_HAC < 0,05 (weekly_loc_eval_exclude: 0,00193, daily_HAC14: 1,17e-05).
2. **ENSO và lợi suất ngô.** Bác bỏ H0 (p_HAC = 0,00113, q_BH = 0,00794); ω² = 0,0088; ε²(KW) = 0,0139; trung bình nhóm: 0,636 / -0,165 / -0,294. Độ nhạy: 6/7 mẫu phụ có p_HAC < 0,05 (ENSO_HAC_lag26: 0,000282, ENSO_HAC_lag52: 0,00017, ENSO_nguong_1.0: 0,00337, daily_HAC14: 0,000854, nua_dau_den_2015: 0,0783, nua_sau: 0,0147, weekly_loc_eval_exclude: 0,00342). Phân tích theo đợt: 8/9 đợt La Niña có r trung bình dương; 7/8 đợt El Niño có r trung bình âm; Mann–Whitney giữa các đợt p = 0,000987; bỏ đợt La Niña có r cao nhất, trung bình r các đợt La Niña còn lại = 0,355%.
3. **Quan hệ đồng thời với tỷ giá và thị trường khác.** Lợi suất tuần của cà phê và USD/BRL cùng tuần có liên hệ âm: ρ = -0,199 (CI95 [-0,252; -0,142]), p_HAC = 2,1e-05, q_BH = 6,3e-05, ρ nửa đầu/nửa sau = -0,181/-0,216 (BRL mất giá đi cùng giá cà phê USD giảm). coffee xa_dxy_ret_5d: ρ = -0,144, q = 6,8e-05; coffee xa_oil_ret_5d: ρ = +0,098, q = 0,005; coffee xa_spx_ret_5d: ρ = +0,123, q = 0,0035; coffee xa_sugar_ret_5d: ρ = +0,147, q = 1,7e-05; corn usd_brl_ret_1w: ρ = -0,138, q = 0,0014; corn xa_dxy_ret_5d: ρ = -0,112, q = 0,00075; corn xa_oil_ret_5d: ρ = +0,119, q = 6,1e-05; corn xa_spx_ret_5d: ρ = +0,083, q = 0,0064.
4. **Lợi suất tuần kế tiếp gần như không liên hệ với các yếu tố quan sát được.** Sau HAC + BH-FDR, 1/38 cặp với r có ý nghĩa; |ρ| lớn nhất chỉ 0,122. Các cặp có ý nghĩa: corn enso_oni: ρ = -0,122 (CI95 [-0,183; -0,068]), p_HAC = 0,0013, q_BH = 0,016, ρ nửa đầu/nửa sau = -0,087/-0,159. Đa biến: R² trong mẫu: cà phê 0,019, ngô 0,023; R² ngoài mẫu (30% cuối): cà phê -0,068, ngô -0,117. Nhóm biến có Wald HAC p < 0,05: Cà phê Thời tiết (p=0,0181, ΔR²=0,009); Ngô Khí hậu (p=0,000342, ΔR²=0,009).
5. **Mùa vụ:** bằng chứng về khác biệt |r| ở giai đoạn thụ phấn của ngô có trong so sánh cặp nhưng **không ổn định**: Không bác bỏ H0 (p_HAC = 0,0519, q_BH = 0,145); ω² = 0,0103; ε²(KW) = 0,0079; trung bình nhóm: 2,744 / 2,776 / 3,547 / 2,506. Độ nhạy: 2/4 mẫu phụ có p_HAC < 0,05 (daily_HAC14: 0,0235, nua_dau_den_2015: 0,096, nua_sau: 0,0113, weekly_loc_eval_exclude: 0,518).

---

## 5. Phân tích hai biến

**Lựa chọn cặp biến.** Không quét mọi tổ hợp. 19 biến giải thích thuộc 6 nhóm được chọn vì mỗi biến đại diện một cơ chế có cơ sở:
động lượng/đảo chiều giá, tụ cụm biến động, thanh khoản, cú sốc thời tiết vùng trồng, tỷ giá/lạm phát/khẩu vị rủi ro, vị thế đầu cơ,
khí hậu và liên thị trường. Tất cả là biến dừng hoặc dạng tỷ lệ/z-score (ADF + KPSS, `01_tinh_dung.csv`), nên tránh được tương quan giả
do hai chuỗi cùng xu hướng. Một số biến có độ bền cao (CPI YoY, z-score 1 năm), nên p-value được tính bằng HAC.

**Phương pháp.** Numerical–numerical: Spearman ρ (chính, bền với ngoại lai và quan hệ đơn điệu phi tuyến) và Pearson; p-value từ hồi quy
y ~ z(x) với HAC; CI95 của ρ bằng block bootstrap; BH-FDR trên 76 phép kiểm định. Categorical–numerical và categorical–categorical
xem mục 3 và 7. Time-series: tương quan chéo theo độ trễ và tương quan trượt 3 năm.

**Kết quả.** Với r: 1/38 cặp có ý nghĩa sau FDR; |ρ| lớn nhất là 0,122. Với |r|: 5/38 cặp.

**Bảng 16.** Các cặp có q_BH < 0,10 (weekly; đầy đủ trong `03_hai_bien_weekly.csv`).

| dataset       | X                   | Y        | n    | ρ      | CI thấp   | CI cao   | p_HAC   | q_BH    | ρ nửa đầu   | ρ nửa sau   |
|:--------------|:--------------------|:---------|:-----|:-------|:----------|:---------|:--------|:--------|:------------|:------------|
| coffee_weekly | ret_2w              | absr_pct | 1167 | 0,116  | 0,058     | 0,170    | < 0,001 | < 0,001 | 0,108       | 0,126       |
| corn_weekly   | px_z_1y             | absr_pct | 1167 | 0,135  | 0,064     | 0,198    | < 0,001 | < 0,001 | 0,065       | 0,171       |
| corn_weekly   | volatility_20d      | absr_pct | 1167 | 0,240  | 0,178     | 0,301    | < 0,001 | < 0,001 | 0,198       | 0,194       |
| corn_weekly   | frost_risk_days_30d | absr_pct | 1167 | -0,150 | -0,218    | -0,081   | < 0,001 | < 0,001 | -0,159      | -0,156      |
| coffee_weekly | px_z_1y             | absr_pct | 1167 | 0,091  | 0,031     | 0,150    | < 0,001 | 0,013   | 0,058       | 0,113       |
| corn_weekly   | enso_oni            | absr_pct | 1167 | -0,084 | -0,159    | -0,011   | 0,005   | 0,051   | -0,094      | -0,034      |
| coffee_weekly | ret_3m              | absr_pct | 1167 | 0,061  | -0,007    | 0,131    | 0,007   | 0,069   | 0,040       | 0,073       |
| coffee_weekly | volatility_20d      | absr_pct | 1167 | 0,079  | 0,012     | 0,140    | 0,008   | 0,071   | 0,072       | 0,082       |
| corn_weekly   | heat_days_30d       | absr_pct | 1167 | 0,112  | 0,046     | 0,176    | 0,011   | 0,082   | 0,117       | 0,134       |
| corn_weekly   | enso_oni            | r_pct    | 1167 | -0,122 | -0,183    | -0,068   | 0,001   | 0,016   | -0,086      | -0,159      |

![Hình 10](../thong_ke/outputs/figures/H10_forest_hai_bien.png)
![Hình 11](../thong_ke/outputs/figures/H11_phan_tan_cap_tieu_bieu.png)
![Hình 12](../thong_ke/outputs/figures/H12_on_dinh_tuong_quan.png)

**Độ nhạy.** 28/76 cặp daily có p Spearman thông thường < 0,05 nhưng không còn ý nghĩa sau HAC+FDR. 5 cặp có ý nghĩa và cùng dấu ở cả 3 mẫu (weekly, daily, weekly đã lọc): coffee ret_2w→absr_pct; corn px_z_1y→absr_pct; corn volatility_20d→absr_pct; corn frost_risk_days_30d→absr_pct; corn enso_oni→r_pct. Con số 28/76 cho thấy nếu bỏ qua chồng lấn cửa sổ và đa kiểm định, phân tích daily sẽ đưa ra
nhiều kết luận "có ý nghĩa" sai.

**Theo độ trễ.** coffee frost_risk_days_30d: 3/27 độ trễ vượt dải 95% (kỳ vọng ngẫu nhiên ≈ 1,4), |ρ| max 0,063; coffee temp_max_anom_7d: 7/27 độ trễ vượt dải 95% (kỳ vọng ngẫu nhiên ≈ 1,4), |ρ| max 0,075; coffee water_balance_anom_90d: 1/27 độ trễ vượt dải 95% (kỳ vọng ngẫu nhiên ≈ 1,4), |ρ| max 0,062; corn heat_days_30d: 12/27 độ trễ vượt dải 95% (kỳ vọng ngẫu nhiên ≈ 1,4), |ρ| max 0,096; corn temp_max_anom_7d: 4/27 độ trễ vượt dải 95% (kỳ vọng ngẫu nhiên ≈ 1,4), |ρ| max 0,106; corn water_balance_anom_90d: 3/27 độ trễ vượt dải 95% (kỳ vọng ngẫu nhiên ≈ 1,4), |ρ| max 0,063. Số độ trễ vượt dải phần lớn xấp xỉ mức kỳ vọng do ngẫu nhiên; các trường hợp vượt nhiều hơn (ví dụ số ngày nóng
của ngô) cũng là biến có chu kỳ năm mạnh, nên cần kiểm soát mùa vụ ở bước đa biến (Hình 13).

![Hình 13](../thong_ke/outputs/figures/H13_tuong_quan_cheo_thoi_tiet.png)

**Quan hệ đồng thời** (lợi suất cùng tuần, chỉ mô tả "cùng biến động", không dùng để dự báo):

**Bảng 17.** `03_quan_he_dong_thoi.csv`.

| crop   | X (cùng tuần)   | n    | ρ       | CI thấp   | CI cao   | q_BH   | rho_nua_dau   | rho_nua_sau   |
|:-------|:----------------|:-----|:--------|:----------|:---------|:-------|:--------------|:--------------|
| coffee | usd_brl_ret_1w  | 1166 | -0,1990 | -0,2520   | -0,1417  | 0,0001 | -0,1814       | -0,2162       |
| coffee | xa_dxy_ret_5d   | 1166 | -0,1443 | -0,2039   | -0,0872  | 0,0001 | -0,1879       | -0,0995       |
| coffee | xa_oil_ret_5d   | 1166 | 0,0976  | 0,0330    | 0,1593   | 0,0050 | 0,1394        | 0,0555        |
| coffee | xa_spx_ret_5d   | 1166 | 0,1228  | 0,0692    | 0,1761   | 0,0035 | 0,1546        | 0,0904        |
| coffee | xa_sugar_ret_5d | 1166 | 0,1472  | 0,0882    | 0,2081   | 0,0000 | 0,1662        | 0,1245        |
| corn   | usd_brl_ret_1w  | 1166 | -0,1384 | -0,2039   | -0,0717  | 0,0014 | -0,1149       | -0,1652       |
| corn   | xa_dxy_ret_5d   | 1166 | -0,1121 | -0,1773   | -0,0488  | 0,0007 | -0,1407       | -0,0681       |
| corn   | xa_oil_ret_5d   | 1166 | 0,1194  | 0,0503    | 0,1788   | 0,0001 | 0,1203        | 0,1223        |
| corn   | xa_spx_ret_5d   | 1166 | 0,0825  | 0,0244    | 0,1456   | 0,0064 | 0,1286        | 0,0297        |

**Diễn giải.** Phân biệt ba loại quan hệ: (i) quan hệ **đồng thời** khá rõ (ví dụ cà phê với USD/BRL, |ρ| ≈ 0,2); (ii) quan hệ **dự báo trong
mẫu** với hướng giá (r) rất yếu: hầu như không có, và cặp còn lại có |ρ| khoảng 0,1; (iii) quan hệ dự báo với **độ lớn biến động** (|r|) rõ hơn
và ổn định qua hai nửa mẫu. Kết quả này ủng hộ H5a; H5b chỉ đúng một phần. Không quan hệ nào được diễn giải là nhân quả.

---

## 6. Phân tích nhiều biến

**Thiết kế.** OLS cho r và |r| với 19 biến chuẩn hóa (z-score theo 70% đầu mẫu) và biến giả mùa vụ; sai số chuẩn HAC. Kiểm định Wald (HAC)
theo từng nhóm biến; ΔR² khi bỏ nhóm; R² ngoài mẫu (ước lượng trên 70% đầu, đánh giá trên 30% cuối). Không đưa vào mô hình mức giá, target
hay `eval_exclude`.

**Đa cộng tuyến.** VIF lớn nhất = 3,95 (`04_vif.csv`), dưới ngưỡng 5, nên giữ toàn bộ biến. Ma trận tương quan ở Hình 14.

![Hình 14](../thong_ke/outputs/figures/H14_ma_tran_tuong_quan.png)

**Bảng 18.** Chẩn đoán mô hình và R² ngoài mẫu (`04_chan_doan_mo_hinh.csv`, `04_ngoai_mau.csv`).

| mat_hang   | Y        | n    | R2     | R2_adj   | R² ngoài mẫu   | Giai đoạn ngoài mẫu từ   | LjungBox_p_lag4   | BreuschPagan_p   | JB_p_phan_du   |
|:-----------|:---------|:-----|:-------|:---------|:---------------|:-------------------------|:------------------|:-----------------|:---------------|
| Cà phê     | r_pct    | 1167 | 0,0185 | 0,0005   | -0,0678        | 2020-02-10               | 0,4613            | 0,0003           | 0,0000         |
| Cà phê     | absr_pct | 1167 | 0,0458 | 0,0283   | -0,0186        | 2020-02-10               | 0,2264            | 0,0512           | 0,0000         |
| Ngô        | r_pct    | 1167 | 0,0232 | 0,0044   | -0,1173        | 2020-02-10               | 0,8271            | 0,0000           | 0,0000         |
| Ngô        | absr_pct | 1167 | 0,1314 | 0,1147   | 0,0439         | 2020-02-10               | 0,0146            | 0,0000           | 0,0000         |

Phần dư có phương sai thay đổi (Breusch–Pagan) và không chuẩn (JB), là lý do dùng HAC. R² ngoài mẫu âm hoặc rất nhỏ nghĩa là các liên hệ
trong mẫu **không** chuyển thành khả năng dự báo ở giai đoạn sau.

**Bảng 19.** p-value Wald HAC theo nhóm biến (`04_kiem_dinh_theo_nhom_bien.csv`).

| Nhóm biến       | p Cà phê |r|   | p Cà phê r   | p Ngô |r|   | p Ngô r   |
|:----------------|:---------------|:-------------|:------------|:----------|
| Khí hậu         | 0,1946         | 0,6324       | 0,0309      | 0,0003    |
| Liên thị trường | 0,2931         | 0,0955       | 0,0046      | 0,6039    |
| Mùa vụ          | 0,0437         | 0,2562       | 0,0001      | 0,3687    |
| Thị trường      | 0,0000         | 0,7897       | 0,0000      | 0,7306    |
| Thời tiết       | 0,5793         | 0,0181       | 0,0000      | 0,5452    |
| Vĩ mô           | 0,0387         | 0,8627       | 0,0228      | 0,7213    |
| Vị thế          | 0,4650         | 0,0964       | 0,0318      | 0,6272    |

![Hình 15](../thong_ke/outputs/figures/H15_he_so_da_bien.png)

**Đa biến có thay đổi nhận định hai biến không?** Mất ý nghĩa khi kiểm soát các nhóm khác + mùa vụ: Cà phê ret_2w→absr_pct; Cà phê px_z_1y→absr_pct. Giữ ý nghĩa và cùng dấu: Ngô enso_oni→r_pct; Ngô px_z_1y→absr_pct; Ngô volatility_20d→absr_pct; Ngô frost_risk_days_30d→absr_pct.

**Bảng 20.** So sánh hai biến và đa biến (`04_so_sanh_hai_bien_da_bien.csv`).

| mat_hang   | Y        | X                   | rho_hai_bien   | q_hai_bien   | he_so_da_bien   | q_da_bien   | thay_doi                     |
|:-----------|:---------|:--------------------|:---------------|:-------------|:----------------|:------------|:-----------------------------|
| Cà phê     | absr_pct | ret_2w              | 0,1159         | 0,0001       | 0,2870          | 0,0650      | Mất ý nghĩa khi kiểm soát    |
| Cà phê     | absr_pct | px_z_1y             | 0,0907         | 0,0134       | 0,3425          | 0,3219      | Mất ý nghĩa khi kiểm soát    |
| Ngô        | r_pct    | enso_oni            | -0,1222        | 0,0160       | -0,4159         | 0,0075      | Giữ ý nghĩa, cùng dấu        |
| Ngô        | absr_pct | px_z_1y             | 0,1351         | 0,0001       | 0,6700          | 0,0000      | Giữ ý nghĩa, cùng dấu        |
| Ngô        | absr_pct | volatility_20d      | 0,2404         | 0,0000       | 0,3444          | 0,0022      | Giữ ý nghĩa, cùng dấu        |
| Ngô        | absr_pct | frost_risk_days_30d | -0,1499        | 0,0000       | -0,5951         | 0,0000      | Giữ ý nghĩa, cùng dấu        |
| Ngô        | absr_pct | heat_days_30d       | 0,1115         | 0,0817       | -0,2761         | 0,0098      | Chỉ có ý nghĩa khi kiểm soát |
| Ngô        | absr_pct | inf_CPI_YoY_pct     | -0,0351        | 0,9136       | -0,1804         | 0,0039      | Chỉ có ý nghĩa khi kiểm soát |
| Ngô        | absr_pct | cot_nc_net_chg_4w   | 0,0399         | 0,6869       | 0,1615          | 0,0334      | Chỉ có ý nghĩa khi kiểm soát |
| Ngô        | absr_pct | xa_oil_ret_21d      | -0,0377        | 0,3742       | -0,1948         | 0,0063      | Chỉ có ý nghĩa khi kiểm soát |

**Kiểm tra nhiễu do chu kỳ năm.** Bền với FE tháng: Ngô enso_oni→r_pct (hệ số -0,42, q=0,00612); Ngô px_z_1y→absr_pct (hệ số +0,64, q=6,87e-06); Ngô volatility_20d→absr_pct (hệ số +0,35, q=0,004); Ngô frost_risk_days_30d→absr_pct (hệ số -0,68, q=0,0315); Ngô inf_CPI_YoY_pct→absr_pct (hệ số -0,17, q=0,00621); Ngô cot_nc_net_chg_4w→absr_pct (hệ số +0,16, q=0,0401); Ngô xa_oil_ret_21d→absr_pct (hệ số -0,20, q=0,00621). Mất khi dùng FE tháng: Ngô heat_days_30d→absr_pct. Chỉ có ý nghĩa với FE tháng: Cà phê temp_max_anom_7d→r_pct (q=0,0265); Cà phê ret_2w→absr_pct (q=0,0259); Ngô ret_3m→absr_pct (q=0,0401).

**Bảng 21.** Kiểm soát bằng 11 biến giả tháng (`04_kiem_tra_fe_thang.csv`).

| mat_hang   | Y        | bien                | he_so_bien_gia_mua_vu   | q_BH_bien_gia_mua_vu   | he_so_FE_thang   | q_BH_FE_thang   | ket_luan                    |
|:-----------|:---------|:--------------------|:------------------------|:-----------------------|:-----------------|:----------------|:----------------------------|
| Cà phê     | r_pct    | temp_max_anom_7d    | 0,4513                  | 0,0919                 | 0,5008           | 0,0265          | Chỉ có ý nghĩa với FE tháng |
| Cà phê     | absr_pct | ret_2w              | 0,2870                  | 0,0650                 | 0,3084           | 0,0259          | Chỉ có ý nghĩa với FE tháng |
| Ngô        | r_pct    | enso_oni            | -0,4159                 | 0,0075                 | -0,4230          | 0,0061          | Bền với FE tháng            |
| Ngô        | absr_pct | ret_3m              | -0,3144                 | 0,0634                 | -0,3508          | 0,0401          | Chỉ có ý nghĩa với FE tháng |
| Ngô        | absr_pct | px_z_1y             | 0,6700                  | 0,0000                 | 0,6431           | 0,0000          | Bền với FE tháng            |
| Ngô        | absr_pct | volatility_20d      | 0,3444                  | 0,0022                 | 0,3511           | 0,0040          | Bền với FE tháng            |
| Ngô        | absr_pct | frost_risk_days_30d | -0,5951                 | 0,0000                 | -0,6775          | 0,0315          | Bền với FE tháng            |
| Ngô        | absr_pct | heat_days_30d       | -0,2761                 | 0,0098                 | -0,1890          | 0,1948          | Mất khi dùng FE tháng       |
| Ngô        | absr_pct | inf_CPI_YoY_pct     | -0,1804                 | 0,0039                 | -0,1742          | 0,0062          | Bền với FE tháng            |
| Ngô        | absr_pct | cot_nc_net_chg_4w   | 0,1615                  | 0,0334                 | 0,1585           | 0,0401          | Bền với FE tháng            |
| Ngô        | absr_pct | xa_oil_ret_21d      | -0,1948                 | 0,0063                 | -0,2043          | 0,0062          | Bền với FE tháng            |

**Tương tác và cấu trúc.** Cà phê: Wald chung p = 0,181; Ngô: Wald chung p = 0,115. Số thành phần cần để đạt 80% phương sai: Cà phê 5; Ngô 5. Thay 5 biến thời tiết bằng 3 PC: Cà phê r_pct: p = 0,627 (5 biến gốc p = 0,0181); Cà phê absr_pct: p = 0,733 (5 biến gốc p = 0,579); Ngô r_pct: p = 0,227 (5 biến gốc p = 0,545); Ngô absr_pct: p = 3,71e-06 (5 biến gốc p = 3,74e-07). Ổn định hệ số theo 3 thời kỳ: `04_on_dinh_he_so_theo_thoi_ky.csv`.

![Hình 16](../thong_ke/outputs/figures/H16_pca_thoi_tiet.png)

**Diễn giải.**
- Với **|r|**, nhóm thị trường (biến động quá khứ, vị trí giá trong biên độ 1 năm) đóng góp nhiều nhất. Với ngô, nhóm thời tiết và mùa vụ
  còn có ý nghĩa sau khi kiểm soát các nhóm khác.
- Với **r**, R² trong mẫu chỉ khoảng 2% và R² ngoài mẫu âm. Khối thời tiết của cà phê có Wald p ≈ 0,02 với r, nhưng đây là 1 trong
  28 kiểm định khối (7 nhóm × 4 mô hình) chưa hiệu chỉnh chung, không hệ số riêng lẻ nào có ý nghĩa sau BH, và kết quả biến mất khi thay
  5 biến thời tiết bằng 3 thành phần chính (F23). Liên hệ ENSO–lợi suất ngô là liên hệ duy nhất có ý nghĩa ổn định, bền với biến giả mùa
  vụ và biến giả tháng.
- Biến "số ngày Tmin ≤ 6°C" của ngô vẫn liên hệ âm với |r| sau khi kiểm soát 11 biến giả tháng, nên không chỉ là hiệu ứng mùa. Tuy vậy,
  cơ chế chưa rõ và đây là biến trung bình 5 bang, nên chỉ ghi nhận là liên hệ thống kê cần kiểm chứng thêm.

---

## 7. ANOVA và kiểm định giả thuyết

### 7.1. Giả thuyết

- **A1 (mùa vụ):** H0: trung bình r (hoặc |r|) tuần kế tiếp bằng nhau giữa các giai đoạn mùa vụ; H1: có ít nhất một nhóm khác.
- **A2 (ENSO):** H0: trung bình r (hoặc |r|) bằng nhau giữa La Niña, Trung tính và El Niño; H1: có ít nhất một nhóm khác.
- **A3 (hai nhân tố):** với |r|: H0 về hiệu ứng chính của mùa vụ, hiệu ứng chính của chế độ biến động, và tương tác bằng 0.

ANOVA không dùng cho `target_binary` (nhị phân); tỷ lệ theo nhóm đã được kiểm định bằng χ² và logit-HAC (Bảng 14). α = 0,05; BH trên
14 kiểm định của họ ANOVA.

### 7.2. Kiểm tra giả định và chọn phương pháp

- **Độc lập:** |phần dư| tự tương quan dương (Hình 17); với ENSO, các tuần cùng một đợt phụ thuộc nhau → **vi phạm**.
- **Phân phối phần dư:** đuôi dày, |r| lệch phải (Q–Q, Hình 17). Với n ≈ 1.100 tuần, định lý giới hạn trung tâm giúp suy luận về trung
  bình, nhưng không giải quyết được phụ thuộc.
- **Đồng nhất phương sai:** Brown–Forsythe bác bỏ ở một số bài (cột Giả định, Bảng 23).
- **Kích thước nhóm:** mất cân bằng (Bảng 7), nhóm nhỏ nhất ≥ 100 tuần.

Vì vậy kiểm định **chính** là hồi quy với biến giả và sai số chuẩn HAC (xử lý cả phương sai thay đổi lẫn tự tương quan), kèm CI block
bootstrap. Welch ANOVA (chỉ xử lý phương sai không đồng nhất) và Kruskal–Wallis (bền với phân phối, nhưng vẫn giả định độc lập) được báo cáo
để tham chiếu.

![Hình 17](../thong_ke/outputs/figures/H17_chan_doan_anova.png)

### 7.3. Kết quả

**Bảng 22.** Kết quả ANOVA, kiểm định chính (`05_bang_ket_qua_anova.csv`).

| Bai   | Nhan_to          | Bien_phu_thuoc   | Mat_hang   | N    | Wald HAC   | df   | p_HAC   | q_BH    | Hieu_ung                     | Ket_luan                                        |
|:------|:-----------------|:-----------------|:-----------|:-----|:-----------|:-----|:--------|:--------|:-----------------------------|:------------------------------------------------|
| A1    | season           | r tuần kế tiếp   | Cà phê     | 1167 | 0,128      | 2    | 0,938   | 0,938   | ω² = 0,0000; ε²(KW) = 0,0004 | Không bác bỏ H0 (p_HAC = 0,938, q_BH = 0,938)   |
| A1    | season           | |r| tuần kế tiếp | Cà phê     | 1167 | 4,056      | 2    | 0,132   | 0,223   | ω² = 0,0022; ε²(KW) = 0,0083 | Không bác bỏ H0 (p_HAC = 0,132, q_BH = 0,223)   |
| A2    | enso_phase       | r tuần kế tiếp   | Cà phê     | 1167 | 0,965      | 2    | 0,617   | 0,665   | ω² = 0,0000; ε²(KW) = 0,0001 | Không bác bỏ H0 (p_HAC = 0,617, q_BH = 0,665)   |
| A2    | enso_phase       | |r| tuần kế tiếp | Cà phê     | 1167 | 8,418      | 2    | 0,015   | 0,069   | ω² = 0,0047; ε²(KW) = 0,0038 | Không bác bỏ H0 (p_HAC = 0,0149, q_BH = 0,0694) |
| A1    | season           | r tuần kế tiếp   | Ngô        | 1167 | 5,898      | 3    | 0,117   | 0,223   | ω² = 0,0034; ε²(KW) = 0,0057 | Không bác bỏ H0 (p_HAC = 0,117, q_BH = 0,223)   |
| A1    | season           | |r| tuần kế tiếp | Ngô        | 1167 | 7,730      | 3    | 0,052   | 0,145   | ω² = 0,0103; ε²(KW) = 0,0079 | Không bác bỏ H0 (p_HAC = 0,0519, q_BH = 0,145)  |
| A2    | enso_phase       | r tuần kế tiếp   | Ngô        | 1167 | 13,565     | 2    | 0,001   | 0,008   | ω² = 0,0088; ε²(KW) = 0,0139 | Bác bỏ H0 (p_HAC = 0,00113, q_BH = 0,00794)     |
| A2    | enso_phase       | |r| tuần kế tiếp | Ngô        | 1167 | 3,861      | 2    | 0,145   | 0,223   | ω² = 0,0031; ε²(KW) = 0,0042 | Không bác bỏ H0 (p_HAC = 0,145, q_BH = 0,223)   |
| A3    | Mùa vụ           | |r| tuần kế tiếp | Cà phê     | 1116 | 1,352      | 2    | 0,509   | 0,593   | partial η² = 0,0032          | Không bác bỏ H0 (p_HAC = 0,509, q_BH = 0,593)   |
| A3    | Chế độ biến động | |r| tuần kế tiếp | Cà phê     | 1116 | 3,670      | 2    | 0,160   | 0,223   | partial η² = 0,0073          | Không bác bỏ H0 (p_HAC = 0,16, q_BH = 0,223)    |
| A3    | Tương tác        | |r| tuần kế tiếp | Cà phê     | 1116 | 6,325      | 4    | 0,176   | 0,224   | partial η² = 0,0059          | Không bác bỏ H0 (p_HAC = 0,176, q_BH = 0,224)   |
| A3    | Mùa vụ           | |r| tuần kế tiếp | Ngô        | 1116 | 6,602      | 3    | 0,086   | 0,200   | partial η² = 0,0027          | Không bác bỏ H0 (p_HAC = 0,0857, q_BH = 0,2)    |
| A3    | Chế độ biến động | |r| tuần kế tiếp | Ngô        | 1116 | 19,896     | 2    | < 0,001 | < 0,001 | partial η² = 0,0548          | Bác bỏ H0 (p_HAC = 4,78e-05, q_BH = 0,00067)    |
| A3    | Tương tác        | |r| tuần kế tiếp | Ngô        | 1116 | 14,023     | 6    | 0,029   | 0,103   | partial η² = 0,0113          | Không bác bỏ H0 (p_HAC = 0,0294, q_BH = 0,103)  |

**Bảng 23.** Kiểm định tham chiếu và tình trạng giả định.

| Bai   | Nhan_to          | Bien_phu_thuoc   | Mat_hang   | Tham_chieu                                                                 | Gia_dinh                                                                   |
|:------|:-----------------|:-----------------|:-----------|:---------------------------------------------------------------------------|:---------------------------------------------------------------------------|
| A1    | season           | r tuần kế tiếp   | Cà phê     | F = 0,06 (p 0,94); Welch F = 0,06 (p 0,939); KW H = 0,42 (p 0,81)          | Phương sai đồng nhất; ACF1 |phần dư| = 0,08; kurtosis phần dư = 2,33       |
| A1    | season           | |r| tuần kế tiếp | Cà phê     | F = 2,31 (p 0,0993); Welch F = 2,43 (p 0,0891); KW H = 9,63 (p 0,0081)     | Phương sai đồng nhất; ACF1 |phần dư| = 0,05; kurtosis phần dư = 8,35       |
| A2    | enso_phase       | r tuần kế tiếp   | Cà phê     | F = 0,41 (p 0,661); Welch F = 0,46 (p 0,634); KW H = 0,06 (p 0,97)         | Phương sai không đồng nhất; ACF1 |phần dư| = 0,08; kurtosis phần dư = 2,27 |
| A2    | enso_phase       | |r| tuần kế tiếp | Cà phê     | F = 3,78 (p 0,0231); Welch F = 4,83 (p 0,00825); KW H = 4,40 (p 0,111)     | Phương sai không đồng nhất; ACF1 |phần dư| = 0,05; kurtosis phần dư = 8,00 |
| A1    | season           | r tuần kế tiếp   | Ngô        | F = 2,32 (p 0,074); Welch F = 1,66 (p 0,176); KW H = 6,65 (p 0,084)        | Phương sai không đồng nhất; ACF1 |phần dư| = 0,16; kurtosis phần dư = 1,98 |
| A1    | season           | |r| tuần kế tiếp | Ngô        | F = 5,07 (p 0,00173); Welch F = 3,69 (p 0,0122); KW H = 9,17 (p 0,0271)    | Phương sai không đồng nhất; ACF1 |phần dư| = 0,14; kurtosis phần dư = 4,60 |
| A2    | enso_phase       | r tuần kế tiếp   | Ngô        | F = 6,15 (p 0,0022); Welch F = 5,83 (p 0,00308); KW H = 16,15 (p 0,000311) | Phương sai đồng nhất; ACF1 |phần dư| = 0,16; kurtosis phần dư = 1,93       |
| A2    | enso_phase       | |r| tuần kế tiếp | Ngô        | F = 2,82 (p 0,0599); Welch F = 3,06 (p 0,0476); KW H = 4,84 (p 0,0888)     | Phương sai đồng nhất; ACF1 |phần dư| = 0,14; kurtosis phần dư = 4,46       |
| A3    | Mùa vụ           | |r| tuần kế tiếp | Cà phê     | F type II = 1,80 (p 0,165)                                                 | Như A1                                                                     |
| A3    | Chế độ biến động | |r| tuần kế tiếp | Cà phê     | F type II = 4,05 (p 0,0176)                                                | Như A1                                                                     |
| A3    | Tương tác        | |r| tuần kế tiếp | Cà phê     | F type II = 1,64 (p 0,161)                                                 | Như A1                                                                     |
| A3    | Mùa vụ           | |r| tuần kế tiếp | Ngô        | F type II = 0,99 (p 0,396)                                                 | Như A1                                                                     |
| A3    | Chế độ biến động | |r| tuần kế tiếp | Ngô        | F type II = 32,02 (p 3,04e-14)                                             | Như A1                                                                     |
| A3    | Tương tác        | |r| tuần kế tiếp | Ngô        | F type II = 2,11 (p 0,0494)                                                | Như A1                                                                     |

**Bảng 24.** Hậu kiểm: các cặp có p < 0,05 theo Games–Howell hoặc theo HAC với hiệu chỉnh Holm (`05_hau_kiem.csv`).

| bai   | mat_hang   | Y   | A                         | B             | chenh_A_tru_B   | hedges_g   | p_GamesHowell   | p_HAC_Holm   |
|:------|:-----------|:----|:--------------------------|:--------------|:----------------|:-----------|:----------------|:-------------|
| A2    | Cà phê     | |r| | El Niño                   | La Niña       | 0,5042          | 0,1925     | 0,0431          | 0,0502       |
| A2    | Cà phê     | |r| | La Niña                   | Trung tính    | -0,5458         | -0,1824    | 0,0141          | 0,0332       |
| A1    | Ngô        | |r| | Ngoài vụ (T12–T3, T6, T8) | Thụ phấn (T7) | -0,8036         | -0,3031    | 0,0470          | 0,1085       |
| A1    | Ngô        | |r| | Thu hoạch (T9–T11)        | Thụ phấn (T7) | -1,0412         | -0,4001    | 0,0064          | 0,0256       |
| A2    | Ngô        | r   | El Niño                   | La Niña       | -0,9294         | -0,2528    | 0,0043          | 0,0026       |
| A2    | Ngô        | r   | La Niña                   | Trung tính    | 0,8012          | 0,2077     | 0,0102          | 0,0036       |
| A2    | Ngô        | |r| | El Niño                   | La Niña       | -0,4752         | -0,1933    | 0,0399          | 0,1527       |

![Hình 18](../thong_ke/outputs/figures/H18_tuong_tac_a3.png)

### 7.4. Phân tích độ nhạy

**Bảng 25.** p_HAC của A1/A2 trên các mẫu phụ (`05_do_nhay_p_HAC.csv`).

| bai   | mat_hang   | Y   | ENSO_HAC_lag26   | ENSO_HAC_lag52   | ENSO_nguong_1.0   | chinh   | daily_HAC14   | nua_dau_den_2015   | nua_sau   | weekly_loc_eval_exclude   |
|:------|:-----------|:----|:-----------------|:-----------------|:------------------|:--------|:--------------|:-------------------|:----------|:--------------------------|
| A1    | Cà phê     | r   | —                | —                | —                 | 0,9381  | 0,8223        | 0,6095             | 0,3377    | 0,8253                    |
| A1    | Cà phê     | |r| | —                | —                | —                 | 0,1316  | 0,2529        | 0,6980             | 0,0730    | 0,0530                    |
| A1    | Ngô        | r   | —                | —                | —                 | 0,1167  | 0,0029        | 0,4856             | 0,0397    | 0,0155                    |
| A1    | Ngô        | |r| | —                | —                | —                 | 0,0519  | 0,0235        | 0,0960             | 0,0113    | 0,5181                    |
| A2    | Cà phê     | r   | 0,6140           | 0,5823           | 0,4669            | 0,6172  | 0,7637        | 0,8702             | 0,6195    | 0,8595                    |
| A2    | Cà phê     | |r| | 0,0216           | 0,0211           | 0,8924            | 0,0149  | 0,0159        | 0,1846             | 0,0663    | 0,2887                    |
| A2    | Ngô        | r   | 0,0003           | 0,0002           | 0,0034            | 0,0011  | 0,0009        | 0,0783             | 0,0147    | 0,0034                    |
| A2    | Ngô        | |r| | 0,2434           | 0,1943           | 0,0069            | 0,1450  | 0,0154        | 0,2388             | 0,6913    | 0,1673                    |

**Bảng 26.** Độ nhạy của A3 (`05_a3_do_nhay.csv`).

| mat_hang   | hang_muc         | mau                     | N    | p_HAC   |
|:-----------|:-----------------|:------------------------|:-----|:--------|
| Cà phê     | Mùa vụ           | weekly_loc_eval_exclude | 513  | 0,5583  |
| Cà phê     | Chế độ biến động | weekly_loc_eval_exclude | 513  | 0,2502  |
| Cà phê     | Tương tác        | weekly_loc_eval_exclude | 513  | 0,6947  |
| Cà phê     | Mùa vụ           | daily_HAC14             | 5397 | 0,0954  |
| Cà phê     | Chế độ biến động | daily_HAC14             | 5397 | 0,0290  |
| Cà phê     | Tương tác        | daily_HAC14             | 5397 | 0,0198  |
| Ngô        | Mùa vụ           | weekly_loc_eval_exclude | 729  | 0,0017  |
| Ngô        | Chế độ biến động | weekly_loc_eval_exclude | 729  | 0,0019  |
| Ngô        | Tương tác        | weekly_loc_eval_exclude | 729  | 0,0170  |
| Ngô        | Mùa vụ           | daily_HAC14             | 5404 | 0,0000  |
| Ngô        | Chế độ biến động | daily_HAC14             | 5404 | 0,0000  |
| Ngô        | Tương tác        | daily_HAC14             | 5404 | 0,0297  |

**Bảng 27.** ENSO phân tích theo từng đợt, với đơn vị là đợt (`05_enso_theo_dot_kiem_dinh.csv`).

| mat_hang   | so_dot_LaNina   | so_dot_ElNino   | so_dot_LaNina_r_duong   | so_dot_ElNino_r_am   | trung_vi_r_LaNina   | trung_vi_r_ElNino   | MannWhitney_p_LaNina_vs_ElNino   | trung_binh_r_LaNina_bo_dot_lon_nhat   |
|:-----------|:----------------|:----------------|:------------------------|:---------------------|:--------------------|:--------------------|:---------------------------------|:--------------------------------------|
| Cà phê     | 9               | 8               | 5                       | 5                    | 0,0976              | -0,2933             | 0,6058                           | -0,4549                               |
| Ngô        | 9               | 8               | 8                       | 7                    | 0,1862              | -0,2932             | 0,0010                           | 0,3551                                |

### 7.5. Kết luận ANOVA

**Bảng 28.** Kết luận từng kiểm định (điền tự động từ Findings Log). Trung bình nhóm theo thứ tự nhóm trong Bảng 7.

| ID   | Bài   | Kiểm định                                    | Kết luận, cỡ hiệu ứng, trung bình nhóm, độ nhạy                                                                                                                                                                                                                                                                                              | Độ tin cậy                                     |
|:-----|:------|:---------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------|
| F24  | A1    | r tuần kế tiếp ~ season (Cà phê)             | Không bác bỏ H0 (p_HAC = 0,938, q_BH = 0,938); ω² = 0,0000; ε²(KW) = 0,0004; trung bình nhóm: 0,076 / 0,195 / 0,143. Độ nhạy: 0/4 mẫu phụ có p_HAC < 0,05 (daily_HAC14: 0,822, nua_dau_den_2015: 0,61, nua_sau: 0,338, weekly_loc_eval_exclude: 0,825).                                                                                      | Cao (đối với kết luận không có bằng chứng)     |
| F25  | A1    | |r| tuần kế tiếp ~ season (Cà phê)           | Không bác bỏ H0 (p_HAC = 0,132, q_BH = 0,223); ω² = 0,0022; ε²(KW) = 0,0083; trung bình nhóm: 3,298 / 3,757 / 3,579. Độ nhạy: 0/4 mẫu phụ có p_HAC < 0,05 (daily_HAC14: 0,253, nua_dau_den_2015: 0,698, nua_sau: 0,073, weekly_loc_eval_exclude: 0,053).                                                                                     | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F26  | A2    | r tuần kế tiếp ~ enso_phase (Cà phê)         | Không bác bỏ H0 (p_HAC = 0,617, q_BH = 0,665); ω² = 0,0000; ε²(KW) = 0,0001; trung bình nhóm: -0,042 / 0,250 / 0,100. Độ nhạy: 0/7 mẫu phụ có p_HAC < 0,05 (ENSO_HAC_lag26: 0,614, ENSO_HAC_lag52: 0,582, ENSO_nguong_1.0: 0,467, daily_HAC14: 0,764, nua_dau_den_2015: 0,87, nua_sau: 0,619, weekly_loc_eval_exclude: 0,86).                | Cao (đối với kết luận không có bằng chứng)     |
| F27  | A2    | |r| tuần kế tiếp ~ enso_phase (Cà phê)       | Không bác bỏ H0 (p_HAC = 0,0149, q_BH = 0,0694); ω² = 0,0047; ε²(KW) = 0,0038; trung bình nhóm: 3,130 / 3,676 / 3,634. Độ nhạy: 3/7 mẫu phụ có p_HAC < 0,05 (ENSO_HAC_lag26: 0,0216, ENSO_HAC_lag52: 0,0211, ENSO_nguong_1.0: 0,892, daily_HAC14: 0,0159, nua_dau_den_2015: 0,185, nua_sau: 0,0663, weekly_loc_eval_exclude: 0,289).         | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F28  | A1    | r tuần kế tiếp ~ season (Ngô)                | Không bác bỏ H0 (p_HAC = 0,117, q_BH = 0,223); ω² = 0,0034; ε²(KW) = 0,0057; trung bình nhóm: 0,138 / 0,271 / -0,770 / -0,034. Độ nhạy: 3/4 mẫu phụ có p_HAC < 0,05 (daily_HAC14: 0,00295, nua_dau_den_2015: 0,486, nua_sau: 0,0397, weekly_loc_eval_exclude: 0,0155).                                                                       | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F29  | A1    | |r| tuần kế tiếp ~ season (Ngô)              | Không bác bỏ H0 (p_HAC = 0,0519, q_BH = 0,145); ω² = 0,0103; ε²(KW) = 0,0079; trung bình nhóm: 2,744 / 2,776 / 3,547 / 2,506. Độ nhạy: 2/4 mẫu phụ có p_HAC < 0,05 (daily_HAC14: 0,0235, nua_dau_den_2015: 0,096, nua_sau: 0,0113, weekly_loc_eval_exclude: 0,518).                                                                          | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F30  | A2    | r tuần kế tiếp ~ enso_phase (Ngô)            | Bác bỏ H0 (p_HAC = 0,00113, q_BH = 0,00794); ω² = 0,0088; ε²(KW) = 0,0139; trung bình nhóm: 0,636 / -0,165 / -0,294. Độ nhạy: 6/7 mẫu phụ có p_HAC < 0,05 (ENSO_HAC_lag26: 0,000282, ENSO_HAC_lag52: 0,00017, ENSO_nguong_1.0: 0,00337, daily_HAC14: 0,000854, nua_dau_den_2015: 0,0783, nua_sau: 0,0147, weekly_loc_eval_exclude: 0,00342). | Cao                                            |
| F31  | A2    | |r| tuần kế tiếp ~ enso_phase (Ngô)          | Không bác bỏ H0 (p_HAC = 0,145, q_BH = 0,223); ω² = 0,0031; ε²(KW) = 0,0042; trung bình nhóm: 2,993 / 2,779 / 2,518. Độ nhạy: 2/7 mẫu phụ có p_HAC < 0,05 (ENSO_HAC_lag26: 0,243, ENSO_HAC_lag52: 0,194, ENSO_nguong_1.0: 0,00694, daily_HAC14: 0,0154, nua_dau_den_2015: 0,239, nua_sau: 0,691, weekly_loc_eval_exclude: 0,167).            | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F32  | A3    | |r| tuần kế tiếp ~ Mùa vụ (Cà phê)           | Không bác bỏ H0 (p_HAC = 0,509, q_BH = 0,593); partial η² = 0,0032; trung bình nhóm: xem 05_a3_trung_binh_o.csv. Độ nhạy: 0/2 mẫu phụ có p_HAC < 0,05 (weekly_loc_eval_exclude: 0,558, daily_HAC14: 0,0954).                                                                                                                                 | Cao (đối với kết luận không có bằng chứng)     |
| F33  | A3    | |r| tuần kế tiếp ~ Chế độ biến động (Cà phê) | Không bác bỏ H0 (p_HAC = 0,16, q_BH = 0,223); partial η² = 0,0073; trung bình nhóm: xem 05_a3_trung_binh_o.csv. Độ nhạy: 1/2 mẫu phụ có p_HAC < 0,05 (weekly_loc_eval_exclude: 0,25, daily_HAC14: 0,029).                                                                                                                                    | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F34  | A3    | |r| tuần kế tiếp ~ Tương tác (Cà phê)        | Không bác bỏ H0 (p_HAC = 0,176, q_BH = 0,224); partial η² = 0,0059; trung bình nhóm: xem 05_a3_trung_binh_o.csv. Độ nhạy: 1/2 mẫu phụ có p_HAC < 0,05 (weekly_loc_eval_exclude: 0,695, daily_HAC14: 0,0198).                                                                                                                                 | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F35  | A3    | |r| tuần kế tiếp ~ Mùa vụ (Ngô)              | Không bác bỏ H0 (p_HAC = 0,0857, q_BH = 0,2); partial η² = 0,0027; trung bình nhóm: xem 05_a3_trung_binh_o.csv. Độ nhạy: 2/2 mẫu phụ có p_HAC < 0,05 (weekly_loc_eval_exclude: 0,00168, daily_HAC14: 3,64e-05).                                                                                                                              | Thấp–trung bình (bằng chứng yếu/không ổn định) |
| F36  | A3    | |r| tuần kế tiếp ~ Chế độ biến động (Ngô)    | Bác bỏ H0 (p_HAC = 4,78e-05, q_BH = 0,00067); partial η² = 0,0548; trung bình nhóm: xem 05_a3_trung_binh_o.csv. Độ nhạy: 2/2 mẫu phụ có p_HAC < 0,05 (weekly_loc_eval_exclude: 0,00193, daily_HAC14: 1,17e-05).                                                                                                                              | Cao                                            |
| F37  | A3    | |r| tuần kế tiếp ~ Tương tác (Ngô)           | Không bác bỏ H0 (p_HAC = 0,0294, q_BH = 0,103); partial η² = 0,0113; trung bình nhóm: xem 05_a3_trung_binh_o.csv. Độ nhạy: 2/2 mẫu phụ có p_HAC < 0,05 (weekly_loc_eval_exclude: 0,017, daily_HAC14: 0,0297).                                                                                                                                | Thấp–trung bình (bằng chứng yếu/không ổn định) |

"Không bác bỏ H0" không có nghĩa là các nhóm bằng nhau, mà là dữ liệu chưa đủ bằng chứng sau khi kiểm soát phụ thuộc thời gian và đa kiểm
định. Cỡ hiệu ứng (ω², ε², partial η²) đều nhỏ: ngay cả khác biệt có ý nghĩa cũng chỉ giải thích dưới khoảng 5% phương sai của |r| và dưới
1% của r.

---

## 8. Mô hình dự báo |r|, trọng số tuần rủi ro và biến quan trọng

Notebook `07` dự báo |r| tuần kế tiếp trên 351 tuần test (10/02/2020 – 26/10/2026) bằng đường trung bình của train, naive,
hồi quy tuyến tính và LSTM. Notebook `09` thêm trọng số tuần rủi ro, shrinkage và permutation importance, tham khảo thang đo của cuộc thi
Kaggle "Hedge fund – Time series forecasting".

**Trọng số.** Mỗi tuần có w ∈ {1, 2, 4}: nhân 2 nếu thuộc giai đoạn rủi ro mùa vụ (ngô T7; cà phê T6–T11), nhân 2 nếu đang ở chế độ
biến động Cao; chỉ dùng thông tin có tại t. Trọng số dùng khi huấn luyện (`sample_weight = sqrt(w + 1)`) và trong thang đo
R²_w = 1 − Σw(y − ŷ)² / Σw(y − ȳ_train)². Score_w = √max(R²_w, 0).

**Shrinkage.** Dự báo được kéo về trung bình train: ŷ′ = ȳ_train + k(ŷ − ȳ_train), k chọn trên 15% tuần cuối của train, không nhìn
test: k = 0,8 với ngô, 0,7 với cà phê.

**Bảng 29.** Kết quả dự báo |r| trên tập test (`09_score_w.csv`).

| Mặt hàng   | Mô hình             | MAE   | RMSE   | R² ngoài mẫu   | R²_w   | Score_w   |
|:-----------|:--------------------|:------|:-------|:---------------|:-------|:----------|
| Cà phê     | Đường trung bình    | 2,423 | 3,470  | 0,000          | 0,000  | 0,000     |
| Cà phê     | Naive               | 3,353 | 4,604  | -0,761         | -0,806 | 0,000     |
| Cà phê     | Hồi quy tuyến tính  | 2,515 | 3,502  | -0,019         | -0,005 | 0,000     |
| Cà phê     | LSTM                | 2,569 | 3,571  | -0,060         | -0,056 | 0,000     |
| Cà phê     | Hồi quy có trọng số | 2,517 | 3,495  | -0,014         | -0,001 | 0,000     |
| Cà phê     | Hồi quy + shrinkage | 2,467 | 3,466  | 0,002          | 0,013  | 0,113     |
| Cà phê     | LSTM có trọng số    | 2,571 | 3,568  | -0,058         | -0,056 | 0,000     |
| Ngô        | Đường trung bình    | 1,771 | 2,245  | 0,000          | 0,000  | 0,000     |
| Ngô        | Naive               | 1,989 | 2,811  | -0,567         | -0,693 | 0,000     |
| Ngô        | Hồi quy tuyến tính  | 1,674 | 2,195  | 0,044          | 0,004  | 0,061     |
| Ngô        | LSTM                | 1,787 | 2,321  | -0,069         | -0,101 | 0,000     |
| Ngô        | Hồi quy có trọng số | 1,674 | 2,191  | 0,048          | 0,014  | 0,119     |
| Ngô        | Hồi quy + shrinkage | 1,673 | 2,175  | 0,062          | 0,035  | 0,187     |
| Ngô        | LSTM có trọng số    | 1,763 | 2,297  | -0,047         | -0,073 | 0,000     |

- R² ngoài mẫu tốt nhất thuộc hồi quy + shrinkage: ngô 0,062, cà phê 0,002 (hồi quy + shrinkage). R²_w tốt nhất:
  ngô 0,035, cà phê 0,013. Mức cải thiện so với đường trung bình nhỏ và chưa có khoảng tin cậy.
- LSTM, kể cả bản có trọng số, không tốt hơn đường trung bình ở mặt hàng nào (R² ngoài mẫu: ngô -0,069 và -0,047; cà phê -0,060 và -0,058).
- Biến quan trọng (permutation importance của hồi quy có trọng số trên tập test: mức giảm R²_w khi xáo trộn một biến 30 lần; Hình 20,
  Bảng 30). Ngô: nhóm Thị trường (0,089) và Thời tiết (0,059) quan trọng nhất; ba biến dẫn đầu là Z-score giá trong 1 năm (`px_z_1y`, 0,162), Số ngày Tmin ≤ 6°C / 30 ngày (`frost_risk_days_30d`, 0,109) và Số ngày Tmax ≥ 32°C / 30 ngày (`heat_days_30d`, 0,094)
  (3/3 biến giữ top 5 ở cả hai nửa tập test). Cà phê: chỉ Lợi suất 2 tuần qua (log) (`ret_2w`, 0,036) đóng góp đáng kể; nhóm Thị trường (0,039).
- Importance đo mô hình dựa vào biến nào, không đo quan hệ nhân quả.

![Hình 19](../thong_ke/outputs/figures/H19_du_bao_test.png)

![Hình 20](../thong_ke/outputs/figures/H20_importance.png)

**Bảng 30.** Permutation importance theo nhóm biến, target |r| (`09_importance_nhom.csv`).

| Mặt hàng   | Hạng   | Nhóm biến       | Số biến   | Mức giảm R²_w   | Độ lệch chuẩn (30 lần)   |
|:-----------|:-------|:----------------|:----------|:----------------|:-------------------------|
| Cà phê     | 1      | Thị trường      | 5         | 0,039           | 0,019                    |
| Cà phê     | 2      | Vĩ mô           | 4         | 0,001           | 0,012                    |
| Cà phê     | 3      | Khí hậu         | 1         | 0,001           | 0,002                    |
| Cà phê     | 4      | Vị thế          | 2         | 0,001           | 0,001                    |
| Cà phê     | 5      | Liên thị trường | 2         | 0,000           | 0,005                    |
| Cà phê     | 6      | Thời tiết       | 5         | -0,009          | 0,010                    |
| Ngô        | 1      | Thị trường      | 5         | 0,089           | 0,041                    |
| Ngô        | 2      | Thời tiết       | 5         | 0,059           | 0,031                    |
| Ngô        | 3      | Liên thị trường | 2         | 0,021           | 0,014                    |
| Ngô        | 4      | Vĩ mô           | 4         | 0,017           | 0,011                    |
| Ngô        | 5      | Khí hậu         | 1         | 0,004           | 0,009                    |
| Ngô        | 6      | Vị thế          | 2         | 0,003           | 0,009                    |

---

## 9. Thảo luận

**Phát hiện quan trọng.** (1) Hướng giá tuần kế tiếp gần như không liên hệ với các yếu tố quan sát được tại t: liên hệ trong mẫu yếu, R²
ngoài mẫu âm. Điều này nhất quán với kết quả mô hình của repo (AUC test của các baseline trong CHANGELOG, lượt 13/11, từ khoảng 0,40 đến 0,66; chỉ 5/20 cặp
 có cận dưới CI 95% trên 0,5 và chưa hiệu chỉnh đa kiểm định) và với tính hiệu quả dạng yếu
của thị trường hàng hóa có thanh khoản cao. (2) Độ lớn biến động thì có cấu trúc: tụ cụm theo chế độ biến động (rõ ở ngô) và liên hệ với vị
trí giá trong biên độ 1 năm (giá cao thì biến động lớn hơn, là hiện tượng thường thấy ở hàng hóa). (3) Liên hệ ổn định nhất với hướng giá
là ENSO đối với ngô: La Niña đi kèm lợi suất tuần trung bình cao hơn El Niño, nhất quán qua hầu hết các đợt và các mẫu phụ. Điều này phù hợp
về cơ chế: La Niña thường đi kèm rủi ro khô hạn ở Vành đai ngô Mỹ, El Niño đi kèm mùa hè thuận lợi hơn. Tuy nhiên, với khoảng 17 đợt
ENSO trong 22 năm, đây là bằng chứng gợi ý, chưa phải kết luận chắc chắn.

**So với kỳ vọng ban đầu.** H5a (liên hệ với r yếu) được ủng hộ. H5b (|r| liên hệ với biến động quá khứ và VIX) được ủng hộ một phần: biến
động quá khứ thì có, VIX thì không có ý nghĩa sau FDR. H2b (|r| cao hơn ở giai đoạn thụ phấn của ngô) chỉ được ủng hộ ở so sánh cặp và
một số mẫu phụ; kiểm định tổng thể HAC + FDR không bác bỏ H0. H3 được ủng hộ rõ với ngô, yếu với cà phê. Kết quả trái kỳ vọng: tính tụ
cụm biến động của cà phê yếu hơn nhiều so với ngô.

**Kết quả không có ý nghĩa** (báo cáo đầy đủ, không lược bỏ): phần lớn biến thời tiết, vĩ mô, COT với r; ENSO với cà phê; độ ẩm vùng trồng
với cả r và |r|; tương tác chế độ biến động × mùa vụ.

**Vấn đề chưa giải thích được.** Vì sao số ngày lạnh của ngô liên hệ âm với |r| ngay cả sau khi kiểm soát tháng; vì sao tụ cụm biến động
của cà phê yếu (có thể do `volatility_20d` 20 phiên phản ứng chậm hơn các cú sốc sương giá/hạn hán đột ngột ở Brazil).

---

## 10. Hạn chế và cải tiến

**Hạn chế dữ liệu.** Thời tiết là trung bình 5 vùng và là reanalysis (có hiệu chỉnh hồi tố); chuỗi giá liên tục từ Yahoo có bước nhảy roll
chưa khử hết ở cà phê (18/119 lần roll lệch ngày, `label_check_report.txt`); 22 năm chỉ chứa khoảng 17 đợt ENSO; ngưỡng nhãn khác nhau
giữa các file.

**Hạn chế phương pháp.** HAC và block bootstrap dựa trên tiệm cận và phụ thuộc vào lựa chọn lag/khối (đã kiểm tra với 6/26/52); mô hình
tuyến tính; kết luận chỉ là liên hệ thống kê trên dữ liệu quan sát.

**Nguy cơ sai lệch.** Dương tính giả do nhiều phép thử (đã dùng BH, nhưng giữa các họ kiểm định chưa hiệu chỉnh chung); nhiễu do chu kỳ
năm (đã kiểm tra bằng FE tháng); lựa chọn biến dựa trên tri thức có trước, không dựa trên kết quả.

**Bảng 31.** Cải tiến đề xuất.

| Cải tiến | Vấn đề giải quyết | Lợi ích kỳ vọng | Chi phí | Ưu tiên | Cách kiểm chứng |
|---|---|---|---|---|---|
| Đặt mẫu chính là weekly, kiểm định bằng HAC + block bootstrap (đã làm) | p-value thổi phồng do chồng lấn/tụ cụm | Kết luận đứng vững khi bị phản biện | Thấp | 1 | So sánh p cổ điển và p HAC (Bảng 22–23) |
| BH-FDR cho mỗi họ kiểm định (đã làm) | Dương tính giả | Giảm kết luận sai | Thấp | 1 | Cột q_BH |
| Phân tích theo đợt ENSO (đã làm) | Cỡ mẫu hiệu dụng nhỏ | Biết kết quả có do vài đợt chi phối không | Thấp | 2 | Bảng 27 |
| Thời tiết theo từng vùng, trọng số theo sản lượng | Trung bình 5 vùng làm loãng cú sốc | Kiểm định cú sốc thời tiết sát thực tế hơn | Trung bình (chạy lại pipeline 06–11) | 2 | Lặp lại NB03–04 với biến mới |
| Biến động thực hiện trong tuần kế tiếp (từ giá daily) thay cho \|r\| | \|r\| là thước đo biến động nhiễu | Tăng độ chính xác khi phân tích biến động | Thấp | 2 | So sánh kết quả A1/A3 |
| Mở rộng dữ liệu trước 2004 | Ít đợt ENSO | Kiểm chứng phát hiện ENSO–ngô | Trung bình | 3 | Lặp lại Bảng 27 |
| Clustering / mô hình GARCH | Chưa cần cho câu hỏi hiện tại | Có thể mô hình hóa tụ cụm tốt hơn | Cao | 4 | Chỉ làm nếu có câu hỏi mới |

---

## 11. Kết luận

- **CH1:** Lợi suất tuần của cả hai mặt hàng có trung bình không khác 0, đuôi dày; cà phê biến động hơn ngô khoảng 1,2 lần, và biến động
  thay đổi mạnh theo năm.
- **CH2a:** Không có bằng chứng vững (sau HAC + FDR) rằng lợi suất hoặc độ lớn biến động khác nhau giữa các giai đoạn mùa vụ. Dấu hiệu |r|
  cao hơn ở giai đoạn thụ phấn của ngô xuất hiện ở so sánh cặp nhưng không ổn định qua các mẫu phụ.
- **CH2b:** Biến động tụ cụm: ở ngô, |r| tuần kế tiếp khác nhau rõ giữa các chế độ biến động hiện tại, bền với mọi mẫu phụ; ở cà phê, hiệu
  ứng yếu: CI cặp Cao–Thấp loại trừ 0 (Bảng 10) nhưng kiểm định tổng thể HAC không có ý nghĩa ở mẫu chính. Không có bằng chứng tương tác với mùa vụ sau hiệu chỉnh.
- **CH2c:** Lợi suất ngô khác nhau giữa các pha ENSO (La Niña cao hơn El Niño), bền với HAC lag dài, block bootstrap 52 tuần, mẫu daily,
  mẫu đã lọc `eval_exclude` và phân tích theo đợt; riêng nửa đầu mẫu chưa đạt ý nghĩa (Bảng 25). Cỡ hiệu ứng nhỏ và số đợt ít. Không có bằng chứng vững cho cà phê. Độ ẩm vùng trồng không cho khác biệt có ý nghĩa.
- **CH3:** Các yếu tố tại t hầu như không liên hệ với hướng giá tuần sau; liên hệ với độ lớn biến động rõ hơn. Phần lớn kết luận hai biến được
  giữ khi kiểm soát đa biến, trừ một số liên hệ của cà phê.
- **CH4:** Dự báo |r| tuần kế tiếp: Ngô: 3 mô hình đạt quy tắc, tốt nhất hồi quy + shrinkage (R² ngoài mẫu 0,062); Cà phê: không mô hình nào đạt quy tắc (MAE và RMSE thấp hơn hai mô hình chuẩn, R² ngoài mẫu > 0). LSTM, kể cả bản có trọng số, không tốt hơn đường trung bình. Mức cải thiện nhỏ, chưa có khoảng tin cậy.

**Giá trị của phân tích.** Kết quả cho thấy trọng tâm hợp lý của đồ án là **mô tả và giải thích rủi ro (biến động)**, chứ không phải dự
báo hướng giá ngắn hạn. Đồng thời, bộ quy trình kiểm định (HAC, bootstrap theo khối, FDR, phân tích độ nhạy) có thể áp dụng lại cho dữ
liệu mới. **Hướng tiếp theo:** thời tiết theo vùng có trọng số sản lượng, thước đo biến động thực hiện, mở rộng dữ liệu để kiểm chứng phát
hiện ENSO–ngô.

---

## Phụ lục A. Kiểm tra tự động (`06_kiem_tra_tu_dong.csv`)

| kiem_tra                                                                               | ket_qua   |
|:---------------------------------------------------------------------------------------|:----------|
| X hợp lệ theo feature_policy (coffee_daily)                                            | Đạt       |
| Không có target/eval_exclude trong X (coffee_daily)                                    | Đạt       |
| X hợp lệ theo feature_policy (coffee_weekly)                                           | Đạt       |
| Không có target/eval_exclude trong X (coffee_weekly)                                   | Đạt       |
| X hợp lệ theo feature_policy (corn_daily)                                              | Đạt       |
| Không có target/eval_exclude trong X (corn_daily)                                      | Đạt       |
| X hợp lệ theo feature_policy (corn_weekly)                                             | Đạt       |
| Không có target/eval_exclude trong X (corn_weekly)                                     | Đạt       |
| Nhóm vol_regime/moisture không đổi khi bỏ dữ liệu tương lai (coffee_weekly, 5 mốc cắt) | Đạt       |
| Nhóm vol_regime/moisture không đổi khi bỏ dữ liệu tương lai (corn_weekly, 5 mốc cắt)   | Đạt       |
| Nhóm vol_regime/moisture không đổi khi bỏ dữ liệu tương lai (corn_daily, 5 mốc cắt)    | Đạt       |
| r_pct = 100 × return_future (coffee_daily)                                             | Đạt       |
| r_pct = 100 × return_future (coffee_weekly)                                            | Đạt       |
| r_pct = 100 × return_future (corn_daily)                                               | Đạt       |
| r_pct = 100 × return_future (corn_weekly)                                              | Đạt       |
| Bảng/hình được trích trong Findings Log tồn tại (38 tham chiếu)                        | Đạt       |

## Phụ lục B. Kiểm toán chất lượng (`06_kiem_toan_chat_luong.csv`)

| Van_de                                                      | Muc_do                  | Bang_chung                                                                  | Vi_sao_quan_trong                                                   | Cach_xu_ly                                                                    | Kiem_chung                                                                |
|:------------------------------------------------------------|:------------------------|:----------------------------------------------------------------------------|:--------------------------------------------------------------------|:------------------------------------------------------------------------------|:--------------------------------------------------------------------------|
| Lợi suất daily chồng lấn làm thổi phồng ý nghĩa             | Critical (đã xử lý)     | 01_tu_tuong_quan_bien_ket_qua.csv; 03_hai_bien_so_sanh_do_nhay.csv          | p-value cổ điển trên daily coi n gấp ~7 lần cỡ mẫu hiệu dụng        | Weekly làm mẫu chính; daily chỉ là độ nhạy với HAC lag 14                     | Cột daily_naive_sig_nhung_HAC_khong trong 03_hai_bien_so_sanh_do_nhay.csv |
| ANOVA cổ điển vi phạm giả định độc lập/đồng nhất phương sai | Major (đã xử lý)        | 05_anova_mot_nhan_to.csv (BrownForsythe_p, ACF1_|phan_du|); H17             | p-value F/Welch/KW có thể quá nhỏ                                   | Kiểm định chính = biến giả + HAC; CI block bootstrap; Welch/KW chỉ tham chiếu | 05_bang_ket_qua_anova.csv                                                 |
| Nhiều phép kiểm định                                        | Major (đã xử lý)        | 03_hai_bien_weekly.csv (76 phép), 05_ho_kiem_dinh_bh.csv (14 phép)          | Kết quả dương tính giả                                              | BH-FDR 5% cho từng họ; hệ số đa biến hiệu chỉnh trong mô hình                 | Cột p_HAC_BH / q_BH                                                       |
| ENSO: phụ thuộc kéo dài nhiều tháng, ít đợt                 | Major (đã kiểm tra)     | 05_do_nhay_p_HAC.csv; 05_enso_theo_dot*.csv                                 | Cỡ mẫu hiệu dụng là số đợt (≈17), không phải số tuần                | HAC lag 26/52, block 26/52, phân tích theo đợt                                | 05_bootstrap_chenh_lech_nhom.csv; 05_enso_theo_dot_kiem_dinh.csv          |
| Nhiễu do chu kỳ năm với biến thời tiết                      | Major (đã kiểm tra)     | 04_kiem_tra_fe_thang.csv                                                    | Số ngày lạnh/nóng có chu kỳ năm giống biến động thị trường          | Kiểm soát bằng biến giả mùa vụ và 11 biến giả tháng                           | Cột ket_luan trong 04_kiem_tra_fe_thang.csv                               |
| Liên hệ trong mẫu ≠ khả năng dự báo                         | Major (đã xử lý)        | 04_ngoai_mau.csv                                                            | R² trong mẫu nhỏ nhưng có ý nghĩa có thể bị hiểu là dự báo được     | Báo cáo R² ngoài mẫu (30% cuối)                                               | 04_ngoai_mau.csv                                                          |
| eval_exclude làm lệch cơ cấu tháng                          | Major (đã xử lý)        | 01_eval_exclude_theo_thang.csv; H02                                         | Lọc theo eval_exclude là chọn mẫu theo cửa sổ tương lai và lệch mùa | Mẫu đầy đủ là chính; mẫu lọc là độ nhạy                                       | 05_do_nhay_p_HAC.csv (cột weekly_loc_eval_exclude)                        |
| Daily và weekly không độc lập                               | Minor (đã xử lý)        | 01_audit mục 11                                                             | Đếm bằng chứng hai lần                                              | Không gộp; không coi là hai xác nhận độc lập                                  | Diễn giải trong báo cáo                                                   |
| Ngưỡng nhãn khác nhau (ngô weekly 1,5%)                     | Minor (đã xử lý)        | 01_kiem_chung_bien_muc_tieu.csv                                             | So sánh tỷ lệ nhãn chéo mặt hàng sai                                | Dùng r liên tục; so sánh chéo dùng cùng ngưỡng 2,5% tính lại                  | 02_mo_ta_loi_suat_tuan.csv                                                |
| Thời tiết là trung bình 5 vùng, reanalysis                  | Minor (chưa xử lý được) | 11_data_integration.py dòng 395–396                                         | Làm loãng cú sốc cục bộ; có hiệu chỉnh hồi tố                       | Ghi hạn chế; hướng cải tiến: phân tích từng vùng có trọng số sản lượng        | —                                                                         |
| Một số liên hệ chỉ ở một mặt hàng/một nửa mẫu               | Minor                   | 03_hai_bien_weekly.csv (rho_nua_dau/sau); 04_on_dinh_he_so_theo_thoi_ky.csv | Kết luận có thể không tổng quát                                     | Ghi độ tin cậy trong Findings Log; không khái quát hóa                        | Findings Log                                                              |
| Không có nhân quả                                           | —                       | Toàn bộ                                                                     | Dữ liệu quan sát, không có thiết kế nhận dạng                       | Mọi kết luận viết là 'liên hệ thống kê'                                       | Báo cáo                                                                   |

## Phụ lục C. Ma trận hoàn thành (`06_ma_tran_hoan_thanh.csv`)

| Yeu_cau                                                                                  | Da_lam     | Bang_chung_File                                                                    | Da_kiem_chung_bang_thuc_thi   | Van_de_con_lai                                        |
|:-----------------------------------------------------------------------------------------|:-----------|:-----------------------------------------------------------------------------------|:------------------------------|:------------------------------------------------------|
| Audit repository & dataset (GitHub × Kaggle)                                             | Có         | 01_audit_du_lieu.ipynb; tables/01_*.csv; version_info.json                         | True                          | Số Version Kaggle chưa được cung cấp (đã ghi SHA-256) |
| Mục tiêu tổng quát, 6 mục tiêu SMART, câu hỏi, giả thuyết, phạm vi                       | Có         | 02 mục 1; tables/02_muc_tieu_cau_hoi.csv                                           | True                          | —                                                     |
| Gom nhóm có cơ sở + độ nhạy ngưỡng                                                       | Có         | 02 mục 3; 02_kich_thuoc_nhom.csv; 02_nhom_do_nhay_nguong.csv                       | True                          | Không dùng clustering (có lý do)                      |
| So sánh nhóm (mô tả, CI, effect size) + biểu đồ                                          | Có         | 02_nhom_*.csv; H03–H09                                                             | True                          | —                                                     |
| Findings Log                                                                             | Có         | outputs/findings_log.csv/.md                                                       | True                          | —                                                     |
| Bivariate: num–num, cat–num, cat–cat, chuỗi thời gian; FDR; ổn định                      | Có         | 03_*.csv; 02_target_theo_che_do_bien_dong.csv; H10–H13                             | True                          | —                                                     |
| Multivariate: tương quan, VIF, hồi quy HAC, tương tác, PCA, ổn định, ngoài mẫu           | Có         | 04_*.csv; H14–H16                                                                  | True                          | —                                                     |
| ANOVA ≥ 2 bài, kiểm tra giả định, Welch/KW/HAC/bootstrap, post-hoc, effect size, độ nhạy | Có (3 bài) | 05_*.csv; H17–H18                                                                  | True                          | —                                                     |
| Notebook chạy lại từ đầu                                                                 | Có         | run_all.sh                                                                         | True                          | —                                                     |
| Báo cáo tiếng Việt                                                                       | Có         | phan-tich-du-lieu/bao_cao/bao_cao_phan_tich_thong_ke.md (sinh bởi build_report.py) | —                             | Kiểm tra sau khi chạy build_report.py                 |
| Kiểm toán chất lượng                                                                     | Có         | 06_kiem_toan_chat_luong.csv; 06_kiem_tra_tu_dong.csv                               | True                          | —                                                     |

## Phụ lục D. Tái lập

```bash
pip install -r requirements.txt statsmodels pingouin seaborn jupytext nbconvert tabulate
# đặt 4 file Kaggle vào dataset/data/processed/
bash phan-tich-du-lieu/thong_ke/run_all.sh
```
