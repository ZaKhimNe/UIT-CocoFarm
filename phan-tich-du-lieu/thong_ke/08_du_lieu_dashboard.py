# %% [markdown]
# # 08 — Dữ liệu cho dashboard Power BI
#
# Ghi 6 file CSV vào `outputs/dashboard/` để nạp vào Power BI Desktop (Get Data → Text/CSV).
# Mọi bảng có cột `mat_hang` (Cà phê / Ngô) để nối một-nhiều với bảng `mat_hang`.
#
# | File | Nguồn | Dùng ở trang |
# |---|---|---|
# | `mat_hang.csv` | 2 dòng: Cà phê, Ngô | Bảng chiều (slicer) |
# | `tuan.csv` | `load(<crop>_weekly)` | Tổng quan (CH1) |
# | `nhom.csv` | `02_nhom_season/vol_regime/enso_phase.csv` | So sánh nhóm (CH2–CH4) |
# | `lien_he.csv` | `03_hai_bien_weekly.csv` | Yếu tố liên hệ (CH5) |
# | `du_bao.csv`, `thang_do.csv` | `07_du_bao_test.csv`, `07_thang_do.csv` | Dự báo (CH6) |
#
# Định dạng: UTF-8 có BOM (hiển thị đúng tiếng Việt), dấu chấm thập phân, ngày dạng YYYY-MM-DD.
# Khi nạp vào Power BI trên máy cài tiếng Việt, chọn locale **English (United States)** để số thập phân được đọc đúng.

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
    }))
tuan = pd.concat(parts, ignore_index=True)
assert tuan.notna().all().all() and (tuan.groupby("mat_hang").chi_so_gia.first().round(9) == 100).all()
info.append(write(tuan, "tuan"))

nhom = pd.concat([pd.read_csv(pc.TAB / f"02_nhom_{g}.csv") for g in ["season", "vol_regime", "enso_phase"]], ignore_index=True)
assert set(nhom.mat_hang) == set(CROPS.values())
info.append(write(nhom, "nhom"))

lien_he = pd.read_csv(pc.TAB / "03_hai_bien_weekly.csv")
lien_he.insert(0, "mat_hang", lien_he["dataset"].map({"coffee_weekly": "Cà phê", "corn_weekly": "Ngô"}))
assert lien_he.mat_hang.notna().all()
info.append(write(lien_he, "lien_he"))

info.append(write(pd.read_csv(pc.TAB / "07_du_bao_test.csv"), "du_bao"))
info.append(write(pd.read_csv(pc.TAB / "07_thang_do.csv"), "thang_do"))
pd.DataFrame(info)

# %% [markdown]
# ## Số liệu tham chiếu cho mục 4.8 (Key Result) — đọc được trên dashboard (ghi vào `outputs/tables/`, không nạp vào Power BI)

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
