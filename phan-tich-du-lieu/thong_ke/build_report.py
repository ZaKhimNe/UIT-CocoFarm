"""
build_report.py — Sinh báo cáo phân tích thống kê (Markdown, tiếng Việt) từ output của notebook 01–06.

Mọi con số trong báo cáo được đọc từ outputs/ tại thời điểm chạy (không gõ tay), nên báo cáo luôn khớp kết quả thực tế.
Chạy: python build_report.py   (sau run_all.sh hoặc sau khi chạy đủ 6 notebook)
Đầu ra: ../bao_cao/bao_cao_phan_tich_thong_ke.md
"""
import json
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT, TAB = HERE / "outputs", HERE / "outputs" / "tables"
DEST = HERE.parent / "bao_cao" / "bao_cao_phan_tich_thong_ke.md"
FIGREL = "../thong_ke/outputs/figures"


def t(name):
    return pd.read_csv(TAB / f"{name}.csv")


def md(df, floatfmt=".3f"):
    return df.to_markdown(index=False, floatfmt=floatfmt)


def pval(p):
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def num(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


V = {}
version = json.load(open(OUT / "version_info.json", encoding="utf-8"))
log = pd.read_csv(OUT / "findings_log.csv")
F = dict(zip(log.ID, log.Phat_hien))
V.update({k: str(v).rstrip(".") for k, v in F.items()})   # ${F01} ... chèn nguyên văn phát hiện (số liệu tự động)
V["commit"] = version["git_commit"][:7]
V["n_findings"] = len(log)

# ── Dữ liệu ──────────────────────────────────────────────────────────────────
basic = t("01_kiem_tra_co_ban")
V["tab_basic"] = md(basic[["dataset", "rows", "cols", "features_policy", "start", "end", "NaN", "dup_rows", "max_gap_days", "khop_README"]]
                    .rename(columns={"dataset": "Dataset", "rows": "Số dòng", "cols": "Số cột", "features_policy": "Biến giải thích",
                                     "start": "Từ", "end": "Đến", "NaN": "NaN", "dup_rows": "Dòng trùng",
                                     "max_gap_days": "Khoảng trống max (ngày)", "khop_README": "Khớp README"}))
acf = t("01_tu_tuong_quan_bien_ket_qua").set_index("dataset")
V["acf_daily_cf"] = num(acf.loc["coffee_daily", "ACF_r_lag1"]); V["acf_daily_cn"] = num(acf.loc["corn_daily", "ACF_r_lag1"])
V["acf_week_cf"] = num(acf.loc["coffee_weekly", "ACF_r_lag1"]); V["acf_week_cn"] = num(acf.loc["corn_weekly", "ACF_r_lag1"])
V["acf_abs_week_cf"] = num(acf.loc["coffee_weekly", "ACF_|r|_lag1"]); V["acf_abs_week_cn"] = num(acf.loc["corn_weekly", "ACF_|r|_lag1"])
ee = t("01_eval_exclude_theo_thang").set_index("month")
V["ee_min"] = num(ee.drop(index=[1, 10]).min().min(), 0); V["ee_max"] = num(ee.max().max(), 0)
roles = t("01_tom_tat_vai_tro_nhom")
rsum = roles.groupby("vai_tro")[["coffee_daily", "coffee_weekly", "corn_daily", "corn_weekly"]].sum().reset_index()
V["tab_roles"] = md(rsum.rename(columns={"vai_tro": "Vai trò biến"}), floatfmt=".0f")
grp = roles[roles.vai_tro.str.startswith("Biến giải thích")][["nhom", "coffee_weekly", "corn_weekly"]]
V["tab_groups_x"] = md(grp.rename(columns={"nhom": "Nhóm biến giải thích", "coffee_weekly": "Cà phê weekly", "corn_weekly": "Ngô weekly"}), floatfmt=".0f")

# ── Mục tiêu ─────────────────────────────────────────────────────────────────
obj = t("02_muc_tieu_cau_hoi")
V["tab_obj"] = md(obj[["ID", "Mục tiêu", "Câu hỏi nghiên cứu", "Biến", "Phương pháp", "Đầu ra"]])
V["tab_hyp"] = md(obj[["ID", "Giả thuyết / kỳ vọng"]])

# ── Mô tả MT1 ────────────────────────────────────────────────────────────────
d = t("02_mo_ta_loi_suat_tuan")
dd = d[d.bien.isin(["r (%)", "|r| (%)"])][["mat_hang", "bien", "n", "mean", "mean_CI95_lo_HAC", "mean_CI95_hi_HAC", "sd", "median", "iqr", "skew", "kurt"]]
V["tab_desc"] = md(dd.rename(columns={"mat_hang": "Mặt hàng", "bien": "Biến", "mean": "TB", "mean_CI95_lo_HAC": "CI95 thấp (HAC)",
                                      "mean_CI95_hi_HAC": "CI95 cao (HAC)", "sd": "SD", "median": "Trung vị", "iqr": "IQR",
                                      "skew": "Độ lệch", "kurt": "Kurtosis dư"}))

# ── So sánh nhóm ─────────────────────────────────────────────────────────────
sizes = t("02_kich_thuoc_nhom")
sz = sizes[sizes.cach_gom.isin(["season", "vol_regime", "enso_phase", "moisture"])].pivot_table(
    index=["cach_gom", "nhom"], columns="mat_hang", values="n").reset_index()
szf = sz.copy()
for c in [c for c in szf.columns if c not in ("cach_gom", "nhom")]:
    szf[c] = szf[c].map(lambda v: "—" if pd.isna(v) else f"{int(v)}")
V["tab_sizes"] = md(szf.rename(columns={"cach_gom": "Cách gom", "nhom": "Nhóm"}), floatfmt=".0f")


def gtab(g, var):
    x = t(f"02_nhom_{g}")
    x = x[x.bien == var][["mat_hang", "nhom", "n", "mean", "mean_CI95_lo", "mean_CI95_hi", "median", "sd",
                          "chenh_vs_tham_chieu", "chenh_CI95_lo", "chenh_CI95_hi"]]
    return md(x.rename(columns={"mat_hang": "Mặt hàng", "nhom": "Nhóm", "mean": "TB", "mean_CI95_lo": "CI95 thấp", "mean_CI95_hi": "CI95 cao",
                                "median": "Trung vị", "sd": "SD", "chenh_vs_tham_chieu": "Chênh vs nhóm đầu",
                                "chenh_CI95_lo": "Chênh CI thấp", "chenh_CI95_hi": "Chênh CI cao"}))


V["tab_season_abs"] = gtab("season", "absr_pct"); V["tab_season_r"] = gtab("season", "r_pct")
V["tab_vol_abs"] = gtab("vol_regime", "absr_pct"); V["tab_enso_r"] = gtab("enso_phase", "r_pct")
V["tab_enso_abs"] = gtab("enso_phase", "absr_pct"); V["tab_moist_abs"] = gtab("moisture", "absr_pct")
ct = t("02_target_theo_che_do_bien_dong")
V["tab_ct"] = md(ct.rename(columns={"mat_hang": "Mặt hàng", "nguong_target": "Ngưỡng nhãn"}), floatfmt=".4f")

# ── Findings log rút gọn ─────────────────────────────────────────────────────
V["tab_log_short"] = md(log[["ID", "Cau_hoi", "Bien_Nhom", "Loai", "Do_tin_cay"]].rename(
    columns={"Cau_hoi": "Câu hỏi", "Bien_Nhom": "Biến / nhóm", "Loai": "Loại", "Do_tin_cay": "Độ tin cậy"}))

# ── Hai biến ─────────────────────────────────────────────────────────────────
b = t("03_hai_bien_weekly")
V["n_biv"] = len(b)
V["n_biv_sig_r"] = int(((b.Y == "r_pct") & (b.p_HAC_BH < 0.05)).sum()); V["n_biv_r"] = int((b.Y == "r_pct").sum())
V["n_biv_sig_a"] = int(((b.Y == "absr_pct") & (b.p_HAC_BH < 0.05)).sum()); V["n_biv_a"] = int((b.Y == "absr_pct").sum())
V["max_abs_rho_r"] = num(b[b.Y == "r_pct"].spearman_rho.abs().max(), 3)
bs = b[b.p_HAC_BH < 0.10].sort_values(["Y", "p_HAC"])[["dataset", "X", "Y", "n", "spearman_rho", "rho_CI95_lo", "rho_CI95_hi",
                                                       "p_HAC", "p_HAC_BH", "rho_nua_dau", "rho_nua_sau"]]
V["tab_biv_sig"] = md(bs.rename(columns={"spearman_rho": "ρ", "rho_CI95_lo": "CI thấp", "rho_CI95_hi": "CI cao", "p_HAC_BH": "q_BH",
                                         "rho_nua_dau": "ρ nửa đầu", "rho_nua_sau": "ρ nửa sau"}), floatfmt=".4f")
sens = t("03_hai_bien_so_sanh_do_nhay")
V["n_daily_naive"] = int(sens.daily_naive_sig_nhung_HAC_khong.sum()); V["n_pairs"] = len(sens)
con = t("03_quan_he_dong_thoi")
V["tab_con"] = md(con[["crop", "X (cùng tuần)", "n", "spearman_rho", "rho_CI95_lo", "rho_CI95_hi", "p_HAC_BH", "rho_nua_dau", "rho_nua_sau"]]
                  .rename(columns={"spearman_rho": "ρ", "rho_CI95_lo": "CI thấp", "rho_CI95_hi": "CI cao", "p_HAC_BH": "q_BH"}), floatfmt=".4f")

# ── Đa biến ──────────────────────────────────────────────────────────────────
vif = t("04_vif")
V["vif_max"] = num(vif.VIF.max())
blk = t("04_kiem_dinh_theo_nhom_bien")
bp = blk.pivot_table(index="nhom", columns=["mat_hang", "Y"], values="p_Wald_HAC")
bp.columns = [f"p {m} {'r' if y == 'r_pct' else '|r|'}" for m, y in bp.columns]
V["tab_blocks"] = md(bp.reset_index().rename(columns={"nhom": "Nhóm biến"}), floatfmt=".4f")
diag = t("04_chan_doan_mo_hinh"); oos = t("04_ngoai_mau")
dg = diag.merge(oos[["mat_hang", "Y", "R2_ngoai_mau", "test_tu"]], on=["mat_hang", "Y"])
V["tab_diag"] = md(dg[["mat_hang", "Y", "n", "R2", "R2_adj", "R2_ngoai_mau", "test_tu", "LjungBox_p_lag4", "BreuschPagan_p", "JB_p_phan_du"]]
                   .rename(columns={"R2_ngoai_mau": "R² ngoài mẫu", "test_tu": "Giai đoạn ngoài mẫu từ"}), floatfmt=".4f")
cmpb = t("04_so_sanh_hai_bien_da_bien")
V["tab_cmp"] = md(cmpb[cmpb.thay_doi != "Không ý nghĩa ở cả hai"][["mat_hang", "Y", "X", "rho_hai_bien", "q_hai_bien", "he_so_da_bien", "q_da_bien", "thay_doi"]],
                  floatfmt=".4f")
fe = t("04_kiem_tra_fe_thang")
V["tab_fe"] = md(fe[fe.ket_luan != "Không ý nghĩa"][["mat_hang", "Y", "bien", "he_so_bien_gia_mua_vu", "q_BH_bien_gia_mua_vu", "he_so_FE_thang", "q_BH_FE_thang", "ket_luan"]],
                 floatfmt=".4f")

# ── ANOVA ────────────────────────────────────────────────────────────────────
an = t("05_bang_ket_qua_anova")
V["tab_anova"] = md(an[["Bai", "Nhan_to", "Bien_phu_thuoc", "Mat_hang", "N", "Thong_ke", "df", "p", "q_BH", "Hieu_ung", "Ket_luan"]]
                    .rename(columns={"Thong_ke": "Wald HAC", "p": "p_HAC"}), floatfmt=".4f")
V["tab_anova_ref"] = md(an[["Bai", "Nhan_to", "Bien_phu_thuoc", "Mat_hang", "Tham_chieu", "Gia_dinh"]])
sp = t("05_do_nhay_p_HAC")
V["tab_anova_sens"] = md(sp, floatfmt=".4f")
s3 = t("05_a3_do_nhay")
V["tab_a3_sens"] = md(s3[["mat_hang", "hang_muc", "mau", "N", "p_HAC"]], floatfmt=".4f")
ph = t("05_hau_kiem")
V["tab_posthoc"] = md(ph[(ph.p_GamesHowell < 0.05) | (ph.p_HAC_Holm < 0.05)][["bai", "mat_hang", "Y", "A", "B", "chenh_A_tru_B", "hedges_g", "p_GamesHowell", "p_HAC_Holm"]],
                      floatfmt=".4f")
ep = t("05_enso_theo_dot_kiem_dinh")
V["tab_ep"] = md(ep, floatfmt=".4f")
fam = t("05_ho_kiem_dinh_bh"); V["n_fam"] = len(fam)
auto = t("06_kiem_tra_tu_dong")
V["tab_auto"] = md(auto)
ac = log[log.Bien_Nhom.str.match(r"^A[123]:")].copy()
ac["Bài"] = ac.Bien_Nhom.str[:2]
ac["Kiểm định"] = ac.Bien_Nhom.str[4:]
ac["Kết luận, cỡ hiệu ứng, trung bình nhóm, độ nhạy"] = ac.Phat_hien.str.replace("|", "\\|", regex=False)
V["tab_anova_concl"] = md(ac[["ID", "Bài", "Kiểm định", "Kết luận, cỡ hiệu ứng, trung bình nhóm, độ nhạy", "Do_tin_cay"]].rename(columns={"Do_tin_cay": "Độ tin cậy"}))
V["tab_audit"] = md(t("06_kiem_toan_chat_luong"))
comp = t("06_ma_tran_hoan_thanh")
V["tab_comp"] = md(comp.astype(object).where(comp.notna(), "—"))
V["fig"] = FIGREL

tpl = Template((HERE / "bao_cao_template.md").read_text(encoding="utf-8"))
text = tpl.substitute(V)
DEST.parent.mkdir(parents=True, exist_ok=True)
DEST.write_text(text, encoding="utf-8")
print("Đã ghi", DEST, f"({len(text):,} ký tự)")
