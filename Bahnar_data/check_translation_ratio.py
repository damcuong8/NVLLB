#!/usr/bin/env python3
"""
Kiểm tra chất lượng trường `vietnamese_translation` trong các file JSON
ở thư mục batch_results_translated.

Phát hiện:
- Bản dịch rỗng / chỉ toàn khoảng trắng.
- Độ dài tiếng Việt lệch quá nhiều so với `bahnar_transcript`.
"""

import json
import os
from pathlib import Path
from typing import Any, List, Dict

# Thư mục chứa kết quả dịch
RESULTS_DIR = Path("/home/uet/cuongdam/S2T/Bahnar_data/batch_results_translated")

# Ngưỡng lệch độ dài (theo số ký tự) giữa bản Bahnar và bản dịch Việt
# char_ratio = len(vietnamese_translation) / len(bahnar_transcript)
MIN_CHAR_RATIO = 0.6   # nhỏ hơn -> nghi ngờ dịch thiếu
MAX_CHAR_RATIO = 1.66    # lớn hơn -> nghi ngờ dịch quá dài / lạc đề

# Ngưỡng lệch theo SỐ TỪ
# word_ratio = #words(vietnamese_translation) / #words(bahnar_transcript)
MIN_WORD_RATIO = 0.6
MAX_WORD_RATIO = 1.66

BAHNAR_FIELD = "bahnar_transcript"
VIET_FIELD = "vietnamese_translation"


def _norm(s: Any) -> str:
    if s is None:
        return ""
    return str(s).strip()


def _analyze_item(item: Dict[str, Any]) -> Dict[str, Any] | None:
    """
    Trả về dict info nếu item có vấn đề, ngược lại None.
    """
    if not isinstance(item, dict):
        return None

    vid = item.get("id")
    bahnar = _norm(item.get(BAHNAR_FIELD, ""))
    viet = _norm(item.get(VIET_FIELD, ""))

    issues: List[str] = []
    char_ratio: float | None = None
    word_ratio: float | None = None

    if not viet:
        issues.append("empty_vietnamese_translation")
    if not bahnar:
        issues.append("empty_bahnar_transcript")
    else:
        # Chỉ tính ratio khi có Bahnar
        lb = len(bahnar)
        lv = len(viet)
        if lb > 0:
            char_ratio = lv / lb
            if lv == 0:
                issues.append("char_ratio_zero")
            else:
                if char_ratio < MIN_CHAR_RATIO:
                    issues.append(f"char_ratio_too_small({char_ratio:.2f})")
                if char_ratio > MAX_CHAR_RATIO:
                    issues.append(f"char_ratio_too_large({char_ratio:.2f})")

        # Ratio theo số từ
        bahnar_words = bahnar.split()
        viet_words = viet.split()
        lbw = len(bahnar_words)
        lvw = len(viet_words)
        if lbw > 0:
            word_ratio = lvw / lbw
            if lvw == 0:
                issues.append("word_ratio_zero")
            else:
                if word_ratio < MIN_WORD_RATIO:
                    issues.append(f"word_ratio_too_small({word_ratio:.2f})")
                if word_ratio > MAX_WORD_RATIO:
                    issues.append(f"word_ratio_too_large({word_ratio:.2f})")

    if not issues:
        return None

    return {
        "id": vid,
        "issues": issues,
        "bahnar_len": len(bahnar),
        "viet_len": len(viet),
        "char_ratio": char_ratio,
        "word_ratio": word_ratio,
        "bahnar_snippet": bahnar[:80] + ("..." if len(bahnar) > 80 else ""),
        "viet_snippet": viet[:80] + ("..." if len(viet) > 80 else ""),
    }


def analyze_file(path: Path) -> List[Dict[str, Any]]:
    """
    Phân tích một file JSON. Chỉ xử lý nếu JSON là list các object.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[SKIP] {path.name} (cannot parse JSON: {e})")
        return []

    if not isinstance(data, list):
        print(f"[SKIP] {path.name} (not a list JSON)")
        return []

    issues: List[Dict[str, Any]] = []
    for item in data:
        info = _analyze_item(item)
        if info:
            issues.append(info)
    return issues


def main():
    if not RESULTS_DIR.exists():
        print(f"Directory not found: {RESULTS_DIR}")
        return

    json_files = sorted([p for p in RESULTS_DIR.glob("*.json") if p.is_file()])
    if not json_files:
        print(f"No JSON files in {RESULTS_DIR}")
        return

    all_results: List[Dict[str, Any]] = []

    for path in json_files:
        file_issues = analyze_file(path)
        if not file_issues:
            continue
        for info in file_issues:
            info_row = {
                "file": path.name,
                "id": info["id"],
                "issues": ";".join(info["issues"]),
                "bahnar_len": info["bahnar_len"],
                "viet_len": info["viet_len"],
                "char_ratio": "" if info["char_ratio"] is None else f"{info['char_ratio']:.2f}",
                "word_ratio": "" if info["word_ratio"] is None else f"{info['word_ratio']:.2f}",
                "bahnar_snippet": info["bahnar_snippet"],
                "viet_snippet": info["viet_snippet"],
            }
            all_results.append(info_row)

    print("=" * 70)
    print("BÁO CÁO KIỂM TRA RATIO vietnamese_translation / bahnar_transcript")
    print("=" * 70)
    print(f"Thư mục: {RESULTS_DIR}")
    print(f"Số file JSON quét: {len(json_files)}")
    print(f"Số bản ghi có vấn đề: {len(all_results)}")

    if not all_results:
        print("Không phát hiện bản dịch rỗng hoặc ratio lệch quá ngưỡng.")
        return

    # In một số dòng mẫu cho dễ xem
    by_file: dict[str, int] = {}
    for row in all_results:
        by_file[row["file"]] = by_file.get(row["file"], 0) + 1

    print("\nSố lỗi theo file:")
    for fname, cnt in sorted(by_file.items()):
        print(f"  {fname}: {cnt}")

    print("\nVí dụ một vài lỗi đầu tiên:")
    for row in all_results[:20]:
        print(
            f"- {row['file']} id={row['id']} "
            f"issues={row['issues']} "
            f"len_bahnar={row['bahnar_len']} len_viet={row['viet_len']} "
            f"char_ratio={row['char_ratio']} word_ratio={row['word_ratio']}"
        )
        print(f"    bahnar: {row['bahnar_snippet']}")
        print(f"    viet  : {row['viet_snippet']}")

    def safe(s: str) -> str:
        return s.replace("\t", " ").replace("\n", " ").strip()

    # Ghi báo cáo ra file text (dễ đọc)
    txt_path = RESULTS_DIR / "translation_ratio_report.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("BÁO CÁO KIỂM TRA RATIO vietnamese_translation / bahnar_transcript\n")
        f.write("=" * 70 + "\n")
        f.write(f"Thư mục: {RESULTS_DIR}\n")
        f.write(f"Số file JSON quét: {len(json_files)}\n")
        f.write(f"Số bản ghi có vấn đề: {len(all_results)}\n\n")
        f.write("Số lỗi theo file:\n")
        for fname, cnt in sorted(by_file.items()):
            f.write(f"  {fname}: {cnt}\n")
        f.write("\n" + "-" * 70 + "\n")
        f.write("CHI TIẾT TỪNG BẢN GHI\n")
        f.write("-" * 70 + "\n")
        for row in all_results:
            f.write(
                f"\n[{row['file']}] id={row['id']} | issues: {row['issues']}\n"
                f"  len_bahnar={row['bahnar_len']} len_viet={row['viet_len']} "
                f"char_ratio={row['char_ratio']} word_ratio={row['word_ratio']}\n"
            )
            f.write(f"  bahnar: {safe(row['bahnar_snippet'])}\n")
            f.write(f"  viet  : {safe(row['viet_snippet'])}\n")

    # Ghi full report ra file TSV (để xử lý sau)
    tsv_path = RESULTS_DIR / "translation_ratio_report.tsv"
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write(
            "file\tid\tissues\tbahnar_len\tviet_len\tchar_ratio\tword_ratio\tbahnar_snippet\tviet_snippet\n"
        )
        for row in all_results:
            f.write(
                f"{row['file']}\t{row['id']}\t{row['issues']}\t"
                f"{row['bahnar_len']}\t{row['viet_len']}\t{row['char_ratio']}\t{row['word_ratio']}\t"
                f"{safe(row['bahnar_snippet'])}\t{safe(row['viet_snippet'])}\n"
            )

    print(f"\nĐã ghi báo cáo text: {txt_path}")
    print(f"Đã ghi báo cáo TSV : {tsv_path}")


if __name__ == "__main__":
    main()

