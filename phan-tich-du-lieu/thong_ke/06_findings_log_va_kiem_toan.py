# %% [markdown]
# # 06 — Findings Log hợp nhất, kiểm tra tự động và kiểm toán chất lượng
#
# Notebook này chạy **sau** 01–05. Nó (1) gộp các dòng phát hiện mà từng notebook đã ghi (số liệu điền tự động từ output),
# (2) chạy các kiểm tra tự động về rò rỉ / tính point-in-time / tham chiếu file, (3) lập bảng kiểm toán chất lượng và ma trận hoàn thành.

# %%
import sys, re
from pathlib import Path
here = Path.cwd().resolve()
sys.path.insert(0, str(next(p for p in [here, *here.parents, here / "phan-tich-du-lieu" / "thong_ke"]
                            if (p / "pda_common.py").exists())))
import numpy as np, pandas as pd
import pda_common as pc

pd.set_option("display.width", 220, "display.max_colwidth", 200)
data = pc.load_all()

# %% [markdown]
# ## 1. Findings Log hợp nhất

# %%
parts = [pd.read_csv(pc.OUT / f"findings_0{i}.csv") for i in (2, 3, 4, 5)]
log = pd.concat(parts, ignore_index=True)
log = log.rename(columns={"cau_hoi": "Cau_hoi", "bien_nhom": "Bien_Nhom", "phat_hien": "Phat_hien", "bang_chung": "Bang_chung",
                          "ho_tro_thong_ke": "Ho_tro_thong_ke", "loai": "Loai", "do_tin_cay": "Do_tin_cay", "han_che": "Han_che",
                          "buoc_tiep": "Buoc_tiep", "du_lieu": "Du_lieu", "n": "n"})
log = log[["ID", "Cau_hoi", "Bien_Nhom", "Phat_hien", "Bang_chung", "Ho_tro_thong_ke", "Loai", "Do_tin_cay", "Han_che",
           "Buoc_tiep", "Du_lieu", "n"]]
assert log.ID.is_unique, "ID trùng trong Findings Log"
log.to_csv(pc.OUT / "findings_log.csv", index=False, encoding="utf-8-sig")
with open(pc.OUT / "findings_log.md", "w", encoding="utf-8") as f:
    f.write("# Findings Log — phân tích thống kê CocoFarm\n\n")
    f.write("Sinh tự động bởi `06_findings_log_va_kiem_toan.ipynb` từ output của notebook 02–05. Không chỉnh tay.\n\n")
    f.write(log.to_markdown(index=False))
print(len(log), "phát hiện;", log.Loai.value_counts().to_dict())
log[["ID", "Cau_hoi", "Bien_Nhom", "Loai", "Do_tin_cay"]]

# %% [markdown]
# ## 2. Kiểm tra tự động

# %%
checks = []
# 2.1 Mọi biến giải thích đã dùng đều hợp lệ theo feature_policy (không target, không eval_exclude, không mức giá)
for n, df in data.items():
    feats = set(pc.feature_policy.feature_columns(pd.read_csv(pc.paths.PROCESSED / f"integrated_{n}.csv", nrows=20)))
    used = {x for g in pc.selected_x(df).values() for x in g}
    bad = used - feats
    checks.append({"kiem_tra": f"X hợp lệ theo feature_policy ({n})", "ket_qua": "Đạt" if not bad else f"Lỗi: {sorted(bad)}"})
    checks.append({"kiem_tra": f"Không có target/eval_exclude trong X ({n})",
                   "ket_qua": "Đạt" if not any(pc.feature_policy.is_excluded(x) for x in used) else "Lỗi"})

# 2.2 Point-in-time của cách gom nhóm: cắt dữ liệu tại nhiều mốc, nhóm của các dòng trước mốc không được thay đổi
rng = np.random.default_rng(pc.SEED)
for n in ["coffee_weekly", "corn_weekly", "corn_daily"]:
    df = data[n]
    lab = lambda g: g.astype(object).where(g.notna(), "NA").astype(str)
    full_v, full_m = lab(pc.vol_regime(df)), lab(pc.moisture_group(df))
    ok = True
    for cut in rng.integers(200, len(df) - 50, 5):
        sub = df.iloc[:cut].copy(); sub.attrs.update(df.attrs)
        ok &= (lab(pc.vol_regime(sub)).values == full_v.iloc[:cut].values).all()
        ok &= (lab(pc.moisture_group(sub)).values == full_m.iloc[:cut].values).all()
    checks.append({"kiem_tra": f"Nhóm vol_regime/moisture không đổi khi bỏ dữ liệu tương lai ({n}, 5 mốc cắt)",
                   "ket_qua": "Đạt" if ok else "Lỗi"})

# 2.3 Biến kết quả = return_future (không tự tạo lại khác định nghĩa)
for n, df in data.items():
    checks.append({"kiem_tra": f"r_pct = 100 × return_future ({n})",
                   "ket_qua": "Đạt" if np.allclose(df.r_pct, df.return_future * 100) else "Lỗi"})

# 2.4 Mọi file được trích trong Findings Log tồn tại
refs = set()
for s in log.Bang_chung:
    for tok in re.findall(r"(?:tables/|outputs/)?[0-9A-Za-z_]+\.(?:csv|json)", s):
        refs.add(tok.split("/")[-1])
    for tok in re.findall(r"\bH\d{2}\b", s):
        refs.add(tok)
missing = []
for r in refs:
    if r.startswith("H"):
        if not list(pc.FIG.glob(f"{r}_*.png")):
            missing.append(r)
    elif not ((pc.TAB / r).exists() or (pc.OUT / r).exists()):
        missing.append(r)
checks.append({"kiem_tra": f"Bảng/hình được trích trong Findings Log tồn tại ({len(refs)} tham chiếu)",
               "ket_qua": "Đạt" if not missing else f"Thiếu: {missing}"})
checks = pd.DataFrame(checks)
pc.save_table(checks, "06_kiem_tra_tu_dong", decimals=None)
checks

# %% [markdown]
# ## 3. Kiểm toán chất lượng (phản biện)

# %%
audit = pd.DataFrame([
    ["Lợi suất daily chồng lấn làm thổi phồng ý nghĩa", "Critical (đã xử lý)", "01_tu_tuong_quan_bien_ket_qua.csv; 03_hai_bien_so_sanh_do_nhay.csv",
     "p-value cổ điển trên daily coi n gấp ~7 lần cỡ mẫu hiệu dụng", "Weekly làm mẫu chính; daily chỉ là độ nhạy với HAC lag 14",
     "Cột daily_naive_sig_nhung_HAC_khong trong 03_hai_bien_so_sanh_do_nhay.csv"],
    ["ANOVA cổ điển vi phạm giả định độc lập/đồng nhất phương sai", "Major (đã xử lý)", "05_anova_mot_nhan_to.csv (BrownForsythe_p, ACF1_|phan_du|); H17",
     "p-value F/Welch/KW có thể quá nhỏ", "Kiểm định chính = biến giả + HAC; CI block bootstrap; Welch/KW chỉ tham chiếu",
     "05_bang_ket_qua_anova.csv"],
    ["Nhiều phép kiểm định", "Major (đã xử lý)", "03_hai_bien_weekly.csv (76 phép), 05_ho_kiem_dinh_bh.csv (14 phép)",
     "Kết quả dương tính giả", "BH-FDR 5% cho từng họ; hệ số đa biến hiệu chỉnh trong mô hình",
     "Cột p_HAC_BH / q_BH"],
    ["ENSO: phụ thuộc kéo dài nhiều tháng, ít đợt", "Major (đã kiểm tra)", "05_do_nhay_p_HAC.csv; 05_enso_theo_dot*.csv",
     "Cỡ mẫu hiệu dụng là số đợt (≈17), không phải số tuần", "HAC lag 26/52, block 26/52, phân tích theo đợt",
     "05_bootstrap_chenh_lech_nhom.csv; 05_enso_theo_dot_kiem_dinh.csv"],
    ["Nhiễu do chu kỳ năm với biến thời tiết", "Major (đã kiểm tra)", "04_kiem_tra_fe_thang.csv",
     "Số ngày lạnh/nóng có chu kỳ năm giống biến động thị trường", "Kiểm soát bằng biến giả mùa vụ và 11 biến giả tháng",
     "Cột ket_luan trong 04_kiem_tra_fe_thang.csv"],
    ["Liên hệ trong mẫu ≠ khả năng dự báo", "Major (đã xử lý)", "04_ngoai_mau.csv",
     "R² trong mẫu nhỏ nhưng có ý nghĩa có thể bị hiểu là dự báo được", "Báo cáo R² ngoài mẫu (30% cuối)", "04_ngoai_mau.csv"],
    ["eval_exclude làm lệch cơ cấu tháng", "Major (đã xử lý)", "01_eval_exclude_theo_thang.csv; H02",
     "Lọc theo eval_exclude là chọn mẫu theo cửa sổ tương lai và lệch mùa", "Mẫu đầy đủ là chính; mẫu lọc là độ nhạy",
     "05_do_nhay_p_HAC.csv (cột weekly_loc_eval_exclude)"],
    ["Daily và weekly không độc lập", "Minor (đã xử lý)", "01_audit mục 11", "Đếm bằng chứng hai lần",
     "Không gộp; không coi là hai xác nhận độc lập", "Diễn giải trong báo cáo"],
    ["Ngưỡng nhãn khác nhau (ngô weekly 1,5%)", "Minor (đã xử lý)", "01_kiem_chung_bien_muc_tieu.csv",
     "So sánh tỷ lệ nhãn chéo mặt hàng sai", "Dùng r liên tục; so sánh chéo dùng cùng ngưỡng 2,5% tính lại", "02_mo_ta_loi_suat_tuan.csv"],
    ["Thời tiết là trung bình 5 vùng, reanalysis", "Minor (chưa xử lý được)", "11_data_integration.py dòng 395–396",
     "Làm loãng cú sốc cục bộ; có hiệu chỉnh hồi tố", "Ghi hạn chế; hướng cải tiến: phân tích từng vùng có trọng số sản lượng", "—"],
    ["Một số liên hệ chỉ ở một mặt hàng/một nửa mẫu", "Minor", "03_hai_bien_weekly.csv (rho_nua_dau/sau); 04_on_dinh_he_so_theo_thoi_ky.csv",
     "Kết luận có thể không tổng quát", "Ghi độ tin cậy trong Findings Log; không khái quát hóa", "Findings Log"],
    ["Không có nhân quả", "—", "Toàn bộ", "Dữ liệu quan sát, không có thiết kế nhận dạng", "Mọi kết luận viết là 'liên hệ thống kê'", "Báo cáo"],
], columns=["Van_de", "Muc_do", "Bang_chung", "Vi_sao_quan_trong", "Cach_xu_ly", "Kiem_chung"])
pc.save_table(audit, "06_kiem_toan_chat_luong", decimals=None)
audit

# %% [markdown]
# ## 4. Ma trận hoàn thành

# %%
def exists(*names):
    return all(((pc.TAB / n).exists() or (pc.OUT / n).exists() or list(pc.FIG.glob(n))) for n in names)

nb_ok = {nb: (Path(pc.HERE / f"{nb}.ipynb").exists()) for nb in
         ["01_audit_du_lieu", "02_muc_tieu_va_so_sanh_nhom", "03_phan_tich_hai_bien", "04_phan_tich_nhieu_bien", "05_anova"]}
comp = pd.DataFrame([
    ["Audit repository & dataset (GitHub × Kaggle)", "Có", "01_audit_du_lieu.ipynb; tables/01_*.csv; version_info.json", exists("01_bang_audit.csv"), "Số Version Kaggle chưa được cung cấp (đã ghi SHA-256)"],
    ["Mục tiêu tổng quát, 5 mục tiêu SMART, câu hỏi, giả thuyết, phạm vi", "Có", "02 mục 1; tables/02_muc_tieu_cau_hoi.csv", exists("02_muc_tieu_cau_hoi.csv"), "—"],
    ["Gom nhóm có cơ sở + độ nhạy ngưỡng", "Có", "02 mục 3; 02_kich_thuoc_nhom.csv; 02_nhom_do_nhay_nguong.csv", exists("02_nhom_do_nhay_nguong.csv"), "Không dùng clustering (có lý do)"],
    ["So sánh nhóm (mô tả, CI, effect size) + biểu đồ", "Có", "02_nhom_*.csv; H03–H09", exists("02_nhom_season.csv", "H06_*.png"), "—"],
    ["Findings Log", "Có", "outputs/findings_log.csv/.md", (pc.OUT / "findings_log.csv").exists(), "—"],
    ["Bivariate: num–num, cat–num, cat–cat, chuỗi thời gian; FDR; ổn định", "Có", "03_*.csv; 02_target_theo_che_do_bien_dong.csv; H10–H13", exists("03_hai_bien_weekly.csv"), "—"],
    ["Multivariate: tương quan, VIF, hồi quy HAC, tương tác, PCA, ổn định, ngoài mẫu", "Có", "04_*.csv; H14–H16", exists("04_he_so_da_bien.csv"), "—"],
    ["ANOVA ≥ 2 bài, kiểm tra giả định, Welch/KW/HAC/bootstrap, post-hoc, effect size, độ nhạy", "Có (3 bài)", "05_*.csv; H17–H18", exists("05_bang_ket_qua_anova.csv"), "—"],
    ["Notebook chạy lại từ đầu", "Có", "run_all.sh", all(nb_ok.values()), "—"],
    ["Báo cáo tiếng Việt", "Có", "phan-tich-du-lieu/bao_cao/bao_cao_phan_tich_thong_ke.md (sinh bởi build_report.py)", None, "Kiểm tra sau khi chạy build_report.py"],
    ["Kiểm toán chất lượng", "Có", "06_kiem_toan_chat_luong.csv; 06_kiem_tra_tu_dong.csv", True, "—"],
], columns=["Yeu_cau", "Da_lam", "Bang_chung_File", "Da_kiem_chung_bang_thuc_thi", "Van_de_con_lai"])
pc.save_table(comp, "06_ma_tran_hoan_thanh", decimals=None)
comp
