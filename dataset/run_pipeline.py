"""
run_pipeline.py — chạy phần dataset 01 → 12 theo đúng thứ tự trong CLAUDE.md
==============================================================================
Thay cho run_pipeline_chain.ps1 và src/pipeline.py (đã lưu trữ trong archive/runners_cu/).

Thứ tự: 01 → 02 → 03 → 03b → 04 → 05 → 06 → 07 → 08 → 09 → 09b → 10 → 11 → 12 → 11
(bước 11 chạy lại sau 12 để áp lag_config_{crop}.json mới).

  python dataset/run_pipeline.py                     # toàn bộ, kể cả cào lại dữ liệu (01–04)
  python dataset/run_pipeline.py --from 05           # bỏ ingestion, dùng dataset/data/raw có sẵn
  python dataset/run_pipeline.py --from 08 --to 11_2
  python dataset/run_pipeline.py --list

Chạy tuần tự, mỗi lần một tiến trình, dừng ngay khi một bước trả mã khác 0. Log từng bước và
manifest (thời gian, mã thoát) ghi vào logs/<run_id>/. Dùng đúng trình thông dịch đang chạy file này.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py

STEPS = [  # (mã bước, file trong dataset/src)
    ("01",   "ingestion/01_market_ingestion.py"),
    ("02",   "ingestion/02_weather_ingestion.py"),
    ("03",   "ingestion/03_macro_ingestion.py"),
    ("03b",  "ingestion/03b_extra_ingestion.py"),
    ("04",   "ingestion/04_farming_ingestion.py"),
    ("05",   "preprocessing/05_weather_anomaly_removal.py"),
    ("06",   "preprocessing/06_weather_preprocessing.py"),
    ("07",   "preprocessing/07_weather_weekly_aggregation.py"),
    ("08",   "preprocessing/08_market_acu_filter.py"),
    ("09",   "preprocessing/09_macro_preprocessing.py"),
    ("09b",  "preprocessing/09b_extra_preprocessing.py"),
    ("10",   "preprocessing/10_farming_preprocessing.py"),
    ("11",   "integration/11_data_integration.py"),
    ("12",   "integration/12_lag_analysis.py"),
    ("11_2", "integration/11_data_integration.py"),   # áp lag_config mới của 12
]
IDS = [s for s, _ in STEPS]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default="01", choices=IDS, help="bước bắt đầu (mặc định 01)")
    ap.add_argument("--to", dest="end", default="11_2", choices=IDS, help="bước kết thúc (mặc định 11_2)")
    ap.add_argument("--run-id", default=datetime.now().strftime("dataset_%Y%m%d_%H%M%S"), help="tên thư mục log")
    ap.add_argument("--list", action="store_true", help="in danh sách bước rồi thoát")
    args = ap.parse_args()

    selected = STEPS[IDS.index(args.start): IDS.index(args.end) + 1]
    if args.list or not selected:
        for sid, rel in STEPS:
            print(f"{sid:>5}  dataset/src/{rel}")
        return 0 if args.list else 2

    log_dir = paths.LOGS / args.run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    manifest = {"run_id": args.run_id, "python": sys.executable, "started": datetime.now().isoformat(timespec="seconds"),
                "steps": []}

    def save():
        (log_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")

    for sid, rel in selected:
        script = paths.SRC / rel
        step = {"step": sid, "script": f"dataset/src/{rel}", "started": datetime.now().isoformat(timespec="seconds")}
        manifest["steps"].append(step)
        save()
        print(f"{step['started']}  START {sid:>4}  {rel}", flush=True)
        t0 = time.monotonic()
        with (log_dir / f"{sid}_{os.path.basename(rel)[:-3]}.log").open("w", encoding="utf-8") as log:
            rc = subprocess.run([sys.executable, "-u", str(script)], cwd=paths.ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT).returncode
        step.update(ended=datetime.now().isoformat(timespec="seconds"), seconds=round(time.monotonic() - t0, 1),
                    returncode=rc)
        save()
        print(f"{step['ended']}  END   {sid:>4}  rc={rc}  ({step['seconds']} s)", flush=True)
        if rc != 0:
            manifest.update(status="FAILED", failed_step=sid)
            save()
            print(f"Dừng ở bước {sid} — xem {log_dir / (sid + '_' + os.path.basename(rel)[:-3] + '.log')}")
            return rc

    manifest.update(status="COMPLETE", ended=datetime.now().isoformat(timespec="seconds"))
    save()
    print(f"Xong {len(selected)} bước — log: {log_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
