#!/usr/bin/env python3
"""
Tạo file CSV val và test từ thư mục bahnarvitextkaggle (valid.*, test.*).
Output: val.csv, test.csv với header Tiếng Bahnar,Tiếng Việt,Tiếng Anh.
"""
import csv
from pathlib import Path
from typing import List, Tuple

DIR = Path(__file__).resolve().parent
KAGGLE_DIR = DIR / "bahnarvitextkaggle"
HEADER = ["Tiếng Bahnar", "Tiếng Việt", "Tiếng Anh"]


def read_parallel(ba_path: Path, vi_path: Path, en_path: Path) -> List[Tuple[str, str, str]]:
    rows = []
    with open(ba_path, "r", encoding="utf-8") as f_ba, \
         open(vi_path, "r", encoding="utf-8") as f_vi, \
         open(en_path, "r", encoding="utf-8") as f_en:
        for ba, vi, en in zip(f_ba, f_vi, f_en):
            rows.append((ba.rstrip("\n"), vi.rstrip("\n"), en.rstrip("\n")))
    return rows


def write_csv(path: Path, rows: List[Tuple[str, str, str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


def main():
    # Val
    val_rows = read_parallel(
        KAGGLE_DIR / "valid.ba",
        KAGGLE_DIR / "valid.vi",
        KAGGLE_DIR / "valid.en",
    )
    write_csv(DIR / "val.csv", val_rows)

    # Test
    test_rows = read_parallel(
        KAGGLE_DIR / "test.ba",
        KAGGLE_DIR / "test.vi",
        KAGGLE_DIR / "test.en",
    )
    write_csv(DIR / "test.csv", test_rows)


if __name__ == "__main__":
    main()
