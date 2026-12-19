# BÁO CÁO PHÂN TÍCH THỐNG KÊ — GIÁ HỢP ĐỒNG TƯƠNG LAI CÀ PHÊ VÀ NGÔ (2004–2026)

*Phần Nhiệm vụ 1–3 của đồ án môn Phân tích dữ liệu. Dữ liệu: Kaggle `zakhim/coffee-and-corn-futures-multi-source-dataset`;
mã nguồn: GitHub `ZaKhimNe/UIT-CocoFarm` (commit `${commit}`). Toàn bộ số liệu trong báo cáo được sinh tự động bởi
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

${tab_obj}

**Bảng 2.** Giả thuyết/kỳ vọng ban đầu (đặt **trước** khi xem kết quả kiểm định).

${tab_hyp}

Các câu hỏi được đánh số như báo cáo Word: CH1 là câu hỏi mô tả; CH2 (gồm CH2a mùa vụ, CH2b chế độ biến động, CH2c ENSO và độ ẩm)
là câu hỏi so sánh nhóm và kiểm định giả thuyết; CH3 là câu hỏi liên hệ giữa các biến; CH4 là câu hỏi dự báo |r| (mục 8).

### 1.3. Phạm vi và giới hạn

- **Đối tượng:** cả cà phê và ngô, phân tích riêng từng mặt hàng (lịch nông vụ, vùng thời tiết, ngưỡng nhãn khác nhau).
- **Tần suất:** *weekly là mẫu kiểm định chính.* Lợi suất 1 tuần của các tuần liền kề gần như không tự tương quan
  (ACF bậc 1: cà phê ${acf_week_cf}, ngô ${acf_week_cn}). Trên daily, biến kết quả là lợi suất 7 phiên nên các dòng liền kề dùng chung
  6/7 cửa sổ (ACF bậc 1: cà phê ${acf_daily_cf}, ngô ${acf_daily_cn}); daily chỉ dùng để kiểm tra độ nhạy, với sai số chuẩn HAC.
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

${tab_basic}

Kiểm chứng công thức biến mục tiêu (`01_kiem_chung_bien_muc_tieu.csv`): `return_future` tính lại từ `Close_rolladj[t+h]/Close_rolladj[t] − 1`
trùng với giá trị trong file tới sai số máy (< 10⁻¹⁵); `target_binary` đúng bằng `return_future > ngưỡng` (2,5%; ngô weekly 1,5%).
Chuỗi `Close_rolladj` được khử roll theo kiểu nhân: ở ngày không roll, lợi suất của nó trùng lợi suất giá giao dịch, nên chỉ dùng
lợi suất chứ không dùng mức giá của chuỗi này.

**Bảng 4.** Vai trò các biến theo `feature_policy.py` (`01_tom_tat_vai_tro_nhom.csv`).

${tab_roles}

**Bảng 5.** Biến giải thích theo nhóm (weekly).

${tab_groups_x}

Các phát hiện audit quan trọng ảnh hưởng tới phương pháp (bảng đầy đủ: `01_bang_audit.csv`):

1. **Phụ thuộc thời gian** (Hình 1): lợi suất daily chồng lấn; độ lớn biến động |r| tụ cụm cả ở weekly
   (ACF bậc 1 của |r|: cà phê ${acf_abs_week_cf}, ngô ${acf_abs_week_cn}).
2. **`eval_exclude` lệch theo tháng** (Hình 2): tỷ lệ dòng bị loại là 0% ở tháng 1 và tháng 10 nhưng ${ee_min}–${ee_max}% ở các tháng khác.
   Nếu dùng mẫu đã lọc làm mẫu chính, so sánh theo mùa vụ sẽ bị lệch; vì vậy mẫu đầy đủ là mẫu chính, mẫu đã lọc là độ nhạy.
3. **Biến vĩ mô trên daily** chỉ đổi giá trị khoảng 1/5 (USD/BRL, VIX, COT) hoặc 1/20 (CPI, ENSO) số dòng (forward-fill từ nguồn
   tuần/tháng) (`01_tan_suat_cap_nhat_bien.csv`).
4. **Đuôi dày**: lợi suất có kurtosis dư > 0, Jarque–Bera bác bỏ chuẩn (`01_phan_phoi_loi_suat.csv`). Ngoại lai là biến động có thật nên
   **không bị loại**; dùng song song thống kê bền vững.
5. **Tính point-in-time:** COT, ENSO, CPI và giá liên thị trường được gắn theo ngày khả dụng trong pipeline; thời tiết là dữ liệu
   reanalysis (có hiệu chỉnh hồi tố) và là trung bình 5 vùng trồng.

![Hình 1](${fig}/H01_tu_tuong_quan.png)
![Hình 2](${fig}/H02_eval_exclude_theo_thang.png)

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

${tab_desc}

- ${F01}.
- ${F02}.
- ${F03}.
- ${F04} (Hình 5).

![Hình 3](${fig}/H03_gia_va_bien_dong.png)
![Hình 4](${fig}/H04_phan_phoi_loi_suat.png)
![Hình 5](${fig}/H05_bien_dong_theo_nam.png)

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

${tab_sizes}

51 tuần đầu không được xếp vào nhóm tercile mở rộng (chưa đủ lịch sử). Nhóm nhỏ nhất là "Thụ phấn (T7)" của ngô.

### 3.3. Kết quả so sánh nhóm

Trung bình mỗi nhóm có CI95 block bootstrap (khối 10 tuần, B = 2.000). Chênh lệch được so với nhóm đầu tiên trong bảng.

**Bảng 8.** |r| theo mùa vụ (`02_nhom_season.csv`).

${tab_season_abs}

**Bảng 9.** r theo mùa vụ.

${tab_season_r}

![Hình 6](${fig}/H06_mua_vu.png)

**Bảng 10.** |r| theo chế độ biến động (`02_nhom_vol_regime.csv`).

${tab_vol_abs}

![Hình 7](${fig}/H07_che_do_bien_dong.png)

**Bảng 11.** r theo pha ENSO (`02_nhom_enso_phase.csv`).

${tab_enso_r}

**Bảng 12.** |r| theo pha ENSO.

${tab_enso_abs}

![Hình 8](${fig}/H08_enso.png)

**Bảng 13.** |r| theo điều kiện độ ẩm (`02_nhom_moisture.csv`).

${tab_moist_abs}

![Hình 9](${fig}/H09_do_am.png)

**Bảng 14.** Tỷ lệ tăng mạnh (`target_binary`) theo chế độ biến động: χ², Cramér's V, logit-HAC (`02_target_theo_che_do_bien_dong.csv`).
Không so sánh mức tỷ lệ giữa hai mặt hàng vì ngưỡng nhãn khác nhau (2,5% và 1,5%).

${tab_ct}

**Diễn giải.**
- Mùa vụ: ${F05}. ${F06}. ${F07}. Đây mới là so sánh từng cặp với CI; kiểm định tổng thể có hiệu chỉnh đa kiểm định nằm ở mục 7.
- Chế độ biến động: ${F08}.
- Tỷ lệ tăng mạnh: ${F09}.
- ENSO: ${F10}.
- Độ ẩm: ${F11}.

---

## 4. Nhật ký phát hiện (Findings Log)

Findings Log đầy đủ gồm ${n_findings} phát hiện, có các cột: câu hỏi, biến/nhóm, phát hiện (số liệu điền tự động), bằng chứng (file),
hỗ trợ thống kê, loại (mô tả / đã kiểm định / độ nhạy), độ tin cậy, hạn chế, bước tiếp theo, dữ liệu và cỡ mẫu. File:
`outputs/findings_log.csv` và `outputs/findings_log.md`.

**Bảng 15.** Danh mục phát hiện (rút gọn).

${tab_log_short}

**Những phát hiện chính, xếp theo độ chắc chắn:**

1. **Biến động tụ cụm (ngô rõ, cà phê yếu).** ${F13}. Trong ANOVA hai nhân tố, hiệu ứng chính của chế độ biến động ở ngô: ${F36}.
2. **ENSO và lợi suất ngô.** ${F30}. Phân tích theo đợt: ${F38}.
3. **Quan hệ đồng thời với tỷ giá và thị trường khác.** ${F17}.
4. **Lợi suất tuần kế tiếp gần như không liên hệ với các yếu tố quan sát được.** ${F12}. Đa biến: ${F19}.
5. **Mùa vụ:** bằng chứng về khác biệt |r| ở giai đoạn thụ phấn của ngô có trong so sánh cặp nhưng **không ổn định**: ${F29}.

---

## 5. Phân tích hai biến

**Lựa chọn cặp biến.** Không quét mọi tổ hợp. 19 biến giải thích thuộc 6 nhóm được chọn vì mỗi biến đại diện một cơ chế có cơ sở:
động lượng/đảo chiều giá, tụ cụm biến động, thanh khoản, cú sốc thời tiết vùng trồng, tỷ giá/lạm phát/khẩu vị rủi ro, vị thế đầu cơ,
khí hậu và liên thị trường. Tất cả là biến dừng hoặc dạng tỷ lệ/z-score (ADF + KPSS, `01_tinh_dung.csv`), nên tránh được tương quan giả
do hai chuỗi cùng xu hướng. Một số biến có độ bền cao (CPI YoY, z-score 1 năm), nên p-value được tính bằng HAC.

**Phương pháp.** Numerical–numerical: Spearman ρ (chính, bền với ngoại lai và quan hệ đơn điệu phi tuyến) và Pearson; p-value từ hồi quy
y ~ z(x) với HAC; CI95 của ρ bằng block bootstrap; BH-FDR trên ${n_biv} phép kiểm định. Categorical–numerical và categorical–categorical
xem mục 3 và 7. Time-series: tương quan chéo theo độ trễ và tương quan trượt 3 năm.

**Kết quả.** Với r: ${n_biv_sig_r}/${n_biv_r} cặp có ý nghĩa sau FDR; |ρ| lớn nhất là ${max_abs_rho_r}. Với |r|: ${n_biv_sig_a}/${n_biv_a} cặp.

**Bảng 16.** Các cặp có q_BH < 0,10 (weekly; đầy đủ trong `03_hai_bien_weekly.csv`).

${tab_biv_sig}

![Hình 10](${fig}/H10_forest_hai_bien.png)
![Hình 11](${fig}/H11_phan_tan_cap_tieu_bieu.png)
![Hình 12](${fig}/H12_on_dinh_tuong_quan.png)

**Độ nhạy.** ${F15}. Con số ${n_daily_naive}/${n_pairs} cho thấy nếu bỏ qua chồng lấn cửa sổ và đa kiểm định, phân tích daily sẽ đưa ra
nhiều kết luận "có ý nghĩa" sai.

**Theo độ trễ.** ${F16}. Số độ trễ vượt dải phần lớn xấp xỉ mức kỳ vọng do ngẫu nhiên; các trường hợp vượt nhiều hơn (ví dụ số ngày nóng
của ngô) cũng là biến có chu kỳ năm mạnh, nên cần kiểm soát mùa vụ ở bước đa biến (Hình 13).

![Hình 13](${fig}/H13_tuong_quan_cheo_thoi_tiet.png)

**Quan hệ đồng thời** (lợi suất cùng tuần, chỉ mô tả "cùng biến động", không dùng để dự báo):

**Bảng 17.** `03_quan_he_dong_thoi.csv`.

${tab_con}

**Diễn giải.** Phân biệt ba loại quan hệ: (i) quan hệ **đồng thời** khá rõ (ví dụ cà phê với USD/BRL, |ρ| ≈ 0,2); (ii) quan hệ **dự báo trong
mẫu** với hướng giá (r) rất yếu: hầu như không có, và cặp còn lại có |ρ| khoảng 0,1; (iii) quan hệ dự báo với **độ lớn biến động** (|r|) rõ hơn
và ổn định qua hai nửa mẫu. Kết quả này ủng hộ H5a; H5b chỉ đúng một phần. Không quan hệ nào được diễn giải là nhân quả.

---

## 6. Phân tích nhiều biến

**Thiết kế.** OLS cho r và |r| với 19 biến chuẩn hóa (z-score theo 70% đầu mẫu) và biến giả mùa vụ; sai số chuẩn HAC. Kiểm định Wald (HAC)
theo từng nhóm biến; ΔR² khi bỏ nhóm; R² ngoài mẫu (ước lượng trên 70% đầu, đánh giá trên 30% cuối). Không đưa vào mô hình mức giá, target
hay `eval_exclude`.

**Đa cộng tuyến.** VIF lớn nhất = ${vif_max} (`04_vif.csv`), dưới ngưỡng 5, nên giữ toàn bộ biến. Ma trận tương quan ở Hình 14.

![Hình 14](${fig}/H14_ma_tran_tuong_quan.png)

**Bảng 18.** Chẩn đoán mô hình và R² ngoài mẫu (`04_chan_doan_mo_hinh.csv`, `04_ngoai_mau.csv`).

${tab_diag}

Phần dư có phương sai thay đổi (Breusch–Pagan) và không chuẩn (JB), là lý do dùng HAC. R² ngoài mẫu âm hoặc rất nhỏ nghĩa là các liên hệ
trong mẫu **không** chuyển thành khả năng dự báo ở giai đoạn sau.

**Bảng 19.** p-value Wald HAC theo nhóm biến (`04_kiem_dinh_theo_nhom_bien.csv`).

${tab_blocks}

![Hình 15](${fig}/H15_he_so_da_bien.png)

**Đa biến có thay đổi nhận định hai biến không?** ${F21}.

**Bảng 20.** So sánh hai biến và đa biến (`04_so_sanh_hai_bien_da_bien.csv`).

${tab_cmp}

**Kiểm tra nhiễu do chu kỳ năm.** ${F21b}.

**Bảng 21.** Kiểm soát bằng 11 biến giả tháng (`04_kiem_tra_fe_thang.csv`).

${tab_fe}

**Tương tác và cấu trúc.** ${F22}. ${F23}. Ổn định hệ số theo 3 thời kỳ: `04_on_dinh_he_so_theo_thoi_ky.csv`.

![Hình 16](${fig}/H16_pca_thoi_tiet.png)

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
${n_fam} kiểm định của họ ANOVA.

### 7.2. Kiểm tra giả định và chọn phương pháp

- **Độc lập:** |phần dư| tự tương quan dương (Hình 17); với ENSO, các tuần cùng một đợt phụ thuộc nhau → **vi phạm**.
- **Phân phối phần dư:** đuôi dày, |r| lệch phải (Q–Q, Hình 17). Với n ≈ 1.100 tuần, định lý giới hạn trung tâm giúp suy luận về trung
  bình, nhưng không giải quyết được phụ thuộc.
- **Đồng nhất phương sai:** Brown–Forsythe bác bỏ ở một số bài (cột Giả định, Bảng 23).
- **Kích thước nhóm:** mất cân bằng (Bảng 7), nhóm nhỏ nhất ≥ 100 tuần.

Vì vậy kiểm định **chính** là hồi quy với biến giả và sai số chuẩn HAC (xử lý cả phương sai thay đổi lẫn tự tương quan), kèm CI block
bootstrap. Welch ANOVA (chỉ xử lý phương sai không đồng nhất) và Kruskal–Wallis (bền với phân phối, nhưng vẫn giả định độc lập) được báo cáo
để tham chiếu.

![Hình 17](${fig}/H17_chan_doan_anova.png)

### 7.3. Kết quả

**Bảng 22.** Kết quả ANOVA, kiểm định chính (`05_bang_ket_qua_anova.csv`).

${tab_anova}

**Bảng 23.** Kiểm định tham chiếu và tình trạng giả định.

${tab_anova_ref}

**Bảng 24.** Hậu kiểm: các cặp có p < 0,05 theo Games–Howell hoặc theo HAC với hiệu chỉnh Holm (`05_hau_kiem.csv`).

${tab_posthoc}

![Hình 18](${fig}/H18_tuong_tac_a3.png)

### 7.4. Phân tích độ nhạy

**Bảng 25.** p_HAC của A1/A2 trên các mẫu phụ (`05_do_nhay_p_HAC.csv`).

${tab_anova_sens}

**Bảng 26.** Độ nhạy của A3 (`05_a3_do_nhay.csv`).

${tab_a3_sens}

**Bảng 27.** ENSO phân tích theo từng đợt, với đơn vị là đợt (`05_enso_theo_dot_kiem_dinh.csv`).

${tab_ep}

### 7.5. Kết luận ANOVA

**Bảng 28.** Kết luận từng kiểm định (điền tự động từ Findings Log). Trung bình nhóm theo thứ tự nhóm trong Bảng 7.

${tab_anova_concl}

"Không bác bỏ H0" không có nghĩa là các nhóm bằng nhau, mà là dữ liệu chưa đủ bằng chứng sau khi kiểm soát phụ thuộc thời gian và đa kiểm
định. Cỡ hiệu ứng (ω², ε², partial η²) đều nhỏ: ngay cả khác biệt có ý nghĩa cũng chỉ giải thích dưới khoảng 5% phương sai của |r| và dưới
1% của r.

---

## 8. Mô hình dự báo |r|, trọng số tuần rủi ro và biến quan trọng

Notebook `07` dự báo |r| tuần kế tiếp trên ${n_test} tuần test (${test_tu} – ${test_den}) bằng đường trung bình của train, naive,
hồi quy tuyến tính và LSTM. Notebook `09` thêm trọng số tuần rủi ro, shrinkage và permutation importance, tham khảo thang đo của cuộc thi
Kaggle "Hedge fund – Time series forecasting".

**Trọng số.** Mỗi tuần có w ∈ {1, 2, 4}: nhân 2 nếu thuộc giai đoạn rủi ro mùa vụ (ngô T7; cà phê T6–T11), nhân 2 nếu đang ở chế độ
biến động Cao; chỉ dùng thông tin có tại t. Trọng số dùng khi huấn luyện (`sample_weight = sqrt(w + 1)`) và trong thang đo
R²_w = 1 − Σw(y − ŷ)² / Σw(y − ȳ_train)². Score_w = √max(R²_w, 0).

**Shrinkage.** Dự báo được kéo về trung bình train: ŷ′ = ȳ_train + k(ŷ − ȳ_train), k chọn trên 15% tuần cuối của train, không nhìn
test: k = ${k_cn} với ngô, ${k_cf} với cà phê.

**Bảng 29.** Kết quả dự báo |r| trên tập test (`09_score_w.csv`).

${tab_model}

- R² ngoài mẫu tốt nhất thuộc ${best_model_cn}: ngô ${r2_best_cn}, cà phê ${r2_best_cf} (${best_model_cf}). R²_w tốt nhất:
  ngô ${r2w_best_cn}, cà phê ${r2w_best_cf}. Mức cải thiện so với đường trung bình nhỏ và chưa có khoảng tin cậy.
- LSTM, kể cả bản có trọng số, không tốt hơn đường trung bình ở mặt hàng nào (R² ngoài mẫu: ngô ${lstm_r2_cn}; cà phê ${lstm_r2_cf}).
- Biến quan trọng (permutation importance của hồi quy có trọng số trên tập test: mức giảm R²_w khi xáo trộn một biến 30 lần; Hình 20,
  Bảng 30). Ngô: nhóm ${g1_cn} (${g1v_cn}) và ${g2_cn} (${g2v_cn}) quan trọng nhất; ba biến dẫn đầu là ${v1_cn}, ${v2_cn} và ${v3_cn}
  (${top5_hai_nua_cn}/3 biến giữ top 5 ở cả hai nửa tập test). Cà phê: chỉ ${v1_cf} đóng góp đáng kể; nhóm ${g1_cf} (${g1v_cf}).
- Importance đo mô hình dựa vào biến nào, không đo quan hệ nhân quả.

![Hình 19](${fig}/H19_du_bao_test.png)

![Hình 20](${fig}/H20_importance.png)

**Bảng 30.** Permutation importance theo nhóm biến, target |r| (`09_importance_nhom.csv`).

${tab_imp_nhom}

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
- **CH4:** ${ch4_ket_luan}

**Giá trị của phân tích.** Kết quả cho thấy trọng tâm hợp lý của đồ án là **mô tả và giải thích rủi ro (biến động)**, chứ không phải dự
báo hướng giá ngắn hạn. Đồng thời, bộ quy trình kiểm định (HAC, bootstrap theo khối, FDR, phân tích độ nhạy) có thể áp dụng lại cho dữ
liệu mới. **Hướng tiếp theo:** thời tiết theo vùng có trọng số sản lượng, thước đo biến động thực hiện, mở rộng dữ liệu để kiểm chứng phát
hiện ENSO–ngô.

---

## Phụ lục A. Kiểm tra tự động (`06_kiem_tra_tu_dong.csv`)

${tab_auto}

## Phụ lục B. Kiểm toán chất lượng (`06_kiem_toan_chat_luong.csv`)

${tab_audit}

## Phụ lục C. Ma trận hoàn thành (`06_ma_tran_hoan_thanh.csv`)

${tab_comp}

## Phụ lục D. Tái lập

```bash
pip install -r requirements.txt statsmodels pingouin seaborn jupytext nbconvert tabulate
# đặt 4 file Kaggle vào dataset/data/processed/
bash phan-tich-du-lieu/thong_ke/run_all.sh
```
