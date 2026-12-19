# %% [markdown]
# # 08 — Dữ liệu cho dashboard HTML
#
# Ghi 9 file CSV vào `outputs/dashboard/` để dashboard HTML đọc (stevedang2805.github.io/cocofarm-dashboard).
# Mọi bảng có cột `mat_hang` (Cà phê / Ngô) để lọc theo mặt hàng.
# Notebook này đọc kết quả của notebook 09, nên `run_all.sh` chạy 09 trước 08.
#
# | File | Nguồn | Dùng ở trang |
# |---|---|---|
# | `mat_hang.csv` | 2 dòng: Cà phê, Ngô | Bảng chiều (slicer) |
# | `tuan.csv` | `load(<crop>_weekly)`, `pc.vol_regime`, `pc.need_weight` | Tổng quan (CH1), Theo nhóm (theo tháng) |
# | `nhom.csv` | `02_nhom_season/vol_regime/enso_phase.csv` | So sánh nhóm (CH2a–CH2c) |
# | `lien_he.csv` | `03_hai_bien_weekly.csv` | Yếu tố liên hệ (CH3) |
# | `du_bao.csv`, `thang_do.csv` | `07_du_bao_test.csv` (+ cột `du_bao_hoi_quy_shrinkage` từ `09_du_bao_test.csv`), `07_thang_do.csv` | Dự báo (CH4) |
# | `score_w.csv` | `09_score_w.csv` | Dự báo (Score_w, R²_w) |
# | `importance.csv`, `importance_nhom.csv` | `09_importance.csv`, `09_importance_nhom.csv` | Yếu tố |
#
# Cột thêm trong `tuan.csv`: `che_do_bien_dong` (Thấp / Trung bình / Cao theo tam phân vị mở rộng; để trống ở 51 tuần đầu
# chưa đủ 52 tuần lịch sử), `px_z_1y`, `heat_days_30d`, `frost_risk_days_30d` (giá trị gốc của dataset) và `w` (trọng số
# "tuần cần thiết" của notebook 09).
#
# Định dạng: UTF-8 có BOM (hiển thị đúng tiếng Việt), dấu chấm thập phân, ngày dạng YYYY-MM-DD.

# %%
import sys
from pathlib import Path
here = Path.cwd().resolve()
sys.path.insert(0, str(next(p for p in [here, *here.parents, here / "phan-tich-du-lieu" / "thong_ke"]
                            if (p / "pda_common.py").exists())))
import pandas as pd
import pda_common as pc

DASH = pc.OUT / "dashboard"
DASH.mkdir(parents=True, exist_ok=True)
CROPS = {"coffee": "Cà phê", "corn": "Ngô"}

def write(df, name):
    path = DASH / f"{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.6f")
    return {"file": path.name, "so_dong": len(df), "so_cot": df.shape[1], "cot": ", ".join(df.columns)}

info = []

# %%
mat_hang = pd.DataFrame({"mat_hang": list(CROPS.values())})
info.append(write(mat_hang, "mat_hang"))

parts = []
for crop, mh in CROPS.items():
    df = pc.load(f"{crop}_weekly")
    parts.append(pd.DataFrame({
        "Date": df["Date"].dt.strftime("%Y-%m-%d"),
        "mat_hang": mh,
        "chi_so_gia": df["Close_rolladj"] / df["Close_rolladj"].iloc[0] * 100,
        "bien_dong_20p": df["volatility_20d"] * 100,
        "r_pct": df["r_pct"],
        "absr_pct": df["absr_pct"],
        "che_do_bien_dong": pc.vol_regime(df).astype(object).where(lambda s: s.notna(), None),
        "px_z_1y": df["px_z_1y"],
        "heat_days_30d": df["heat_days_30d"],
        "frost_risk_days_30d": df["frost_risk_days_30d"],
        "w": pc.need_weight(df)["w"],
    }))
tuan = pd.concat(parts, ignore_index=True)
assert tuan.drop(columns="che_do_bien_dong").notna().all().all()
assert (tuan.groupby("mat_hang").chi_so_gia.first().round(9) == 100).all()
assert tuan.groupby("mat_hang").che_do_bien_dong.apply(lambda s: s.isna().sum()).eq(51).all()   # 51 tuần đầu chưa xếp nhóm
info.append(write(tuan, "tuan"))

nhom = pd.concat([pd.read_csv(pc.TAB / f"02_nhom_{g}.csv") for g in ["season", "vol_regime", "enso_phase"]], ignore_index=True)
assert set(nhom.mat_hang) == set(CROPS.values())
info.append(write(nhom, "nhom"))

lien_he = pd.read_csv(pc.TAB / "03_hai_bien_weekly.csv")
lien_he.insert(0, "mat_hang", lien_he["dataset"].map({"coffee_weekly": "Cà phê", "corn_weekly": "Ngô"}))
assert lien_he.mat_hang.notna().all()
info.append(write(lien_he, "lien_he"))

du_bao = pd.read_csv(pc.TAB / "07_du_bao_test.csv")
# Thêm dự báo của hồi quy có trọng số + shrinkage (notebook 09) để vẽ cùng 4 mô hình của notebook 07
p09 = pd.read_csv(pc.TAB / "09_du_bao_test.csv")
p09 = p09[p09["target"] == "absr_pct"][["Date", "mat_hang", "Hồi quy + shrinkage"]].rename(
    columns={"Hồi quy + shrinkage": "du_bao_hoi_quy_shrinkage"})
n0 = len(du_bao)
du_bao = du_bao.merge(p09, on=["Date", "mat_hang"], how="left", validate="one_to_one")
assert len(du_bao) == n0 and du_bao["du_bao_hoi_quy_shrinkage"].notna().all()
info.append(write(du_bao, "du_bao"))
info.append(write(pd.read_csv(pc.TAB / "07_thang_do.csv"), "thang_do"))

# Kết quả notebook 09: thang đo có trọng số và biến quan trọng
for src, name in [("09_score_w", "score_w"), ("09_importance", "importance"), ("09_importance_nhom", "importance_nhom")]:
    d = pd.read_csv(pc.TAB / f"{src}.csv")
    assert set(d.mat_hang) == set(CROPS.values()), src
    info.append(write(d, name))
pd.DataFrame(info)

# %% [markdown]
# ## Số liệu tham chiếu cho mục 4.8 (Key Result) — đọc được trên dashboard (ghi vào `outputs/tables/`, không phải file của dashboard)

# %%
n = nhom.set_index(["mat_hang", "cach_gom", "bien", "nhom"])
td = pd.read_csv(pc.TAB / "07_thang_do.csv").set_index(["mat_hang", "mo_hinh"])
kr = pd.DataFrame([
    {"trang": "So sánh nhóm", "noi_dung": "|r| ngô: chế độ biến động Cao − Thấp (điểm %)",
     "gia_tri": n.loc[("Ngô", "vol_regime", "absr_pct", "Cao"), "mean"] - n.loc[("Ngô", "vol_regime", "absr_pct", "Thấp"), "mean"]},
    {"trang": "So sánh nhóm", "noi_dung": "r ngô trung bình tuần khi La Niña (%)", "gia_tri": n.loc[("Ngô", "enso_phase", "r_pct", "La Niña"), "mean"]},
    {"trang": "So sánh nhóm", "noi_dung": "r ngô trung bình tuần khi El Niño (%)", "gia_tri": n.loc[("Ngô", "enso_phase", "r_pct", "El Niño"), "mean"]},
    {"trang": "Dự báo", "noi_dung": "MAE hồi quy tuyến tính, ngô (điểm %)", "gia_tri": td.loc[("Ngô", "Hồi quy tuyến tính"), "MAE"]},
    {"trang": "Dự báo", "noi_dung": "MAE đường trung bình, ngô (điểm %)", "gia_tri": td.loc[("Ngô", "Đường trung bình"), "MAE"]},
    {"trang": "Tổng quan", "noi_dung": "Trung bình |r| tuần, cà phê / ngô (%)",
     "gia_tri": " / ".join(f"{tuan[tuan.mat_hang == m].absr_pct.mean():.2f}" for m in CROPS.values())},
])
pc.save_table(kr.astype({"gia_tri": str}), "08_key_result_tham_chieu", decimals=None)
kr
