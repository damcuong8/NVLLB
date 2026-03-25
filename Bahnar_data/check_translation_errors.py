#!/usr/bin/env python3
"""
Kiểm tra cột Translation trong các file CSV của vad_asr_output.
Phát hiện: lặp ký tự, lặp dấu, lỗi inference (rỗng, lặp từ/cụm, text bất thường).
"""

import os
import re
import pandas as pd
from pathlib import Path
from collections import Counter

# Thư mục chứa CSV
VAD_ASR_DIR = "/home/uet/cuongdam/S2T/Bahnar_data/vad_asr_output"
TRANSLATION_COL = "Translation"

# Ngưỡng có thể chỉnh
MIN_LEN_VALID = 2          # Dưới đây coi là nghi ngờ (trừ khi segment rất ngắn)
REPEAT_CHAR_LEN = 4        # Cùng 1 ký tự lặp >= 4 lần → lỗi
REPEAT_WORD_MIN = 3        # Cùng 1 từ lặp >= 3 lần liên tiếp → lỗi
MAX_REPEAT_DIACRITIC = 3   # Cùng 1 ký tự có dấu (hoặc dấu) lặp >= 3 → lỗi
REPEAT_PHRASE_WORDS = 4    # Cụm 4 từ lặp 2 lần trở lên → nghi ngờ
CONTEXT_CHARS = 35         # Số ký tự (hoặc từ) lấy hai bên chỗ lỗi để hiển thị


def _normalize(s):
    if not isinstance(s, str):
        return ""
    return s.strip()


def _mark_span(text, start, end, ctx_margin=CONTEXT_CHARS):
    """Lấy đoạn text từ start đến end, thêm context hai bên, đánh dấu <<<lỗi>>>."""
    ctx_start = max(0, start - ctx_margin)
    ctx_end = min(len(text), end + ctx_margin)
    ctx = text[ctx_start:ctx_end]
    err_start = start - ctx_start
    err_end = end - ctx_start
    return ctx[:err_start] + "<<<" + ctx[err_start:err_end] + ">>>" + ctx[err_end:]


def _get_repeated_chars_location(text, min_repeat=REPEAT_CHAR_LEN):
    """Vị trí lỗi: chuỗi ký tự lặp + context xung quanh."""
    pattern = re.compile(r"(.)\1{" + str(min_repeat - 1) + r",}")
    m = pattern.search(text)
    if not m:
        return None
    return _mark_span(text, m.start(), m.end())


def _get_repeated_diacritics_location(text, max_repeat=MAX_REPEAT_DIACRITIC):
    diacritic = re.compile(
        r"([a-zA-Zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ])\1{"
        + str(max_repeat - 1) + r",}",
        re.IGNORECASE,
    )
    m = diacritic.search(text)
    if not m:
        return None
    return _mark_span(text, m.start(), m.end())


def _get_word_spans(text):
    """Trả về list (start, end, word) cho mỗi từ."""
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"\b(\S+)\b", text)]


def _get_repeated_words_location(text, min_repeat=REPEAT_WORD_MIN):
    """Vị trí lỗi: từ lặp liên tiếp + context xung quanh."""
    spans = _get_word_spans(text)
    if len(spans) < min_repeat:
        return None
    i = 0
    while i <= len(spans) - min_repeat:
        w = spans[i][2]
        j = i + 1
        while j < len(spans) and spans[j][2] == w:
            j += 1
        if j - i >= min_repeat:
            start = spans[i][0]
            end = spans[j - 1][1]
            return _mark_span(text, start, end)
        i = j
    return None


def _get_repeated_phrase_location(text, phrase_len=REPEAT_PHRASE_WORDS):
    """
    Chỉ báo lỗi khi cùng một CỤM TỪ lặp LIÊN TIẾP (back-to-back), ví dụ:
    "đi đi đi" hoặc "bà con bà con" → lỗi inference.
    Cụm xuất hiện 2 lần rải rác trong câu (như "bà con và các bạn" ... "bà con và các bạn") là bình thường.
    """
    words = re.findall(r"\b(\S+)\b", text)
    if len(words) < phrase_len * 2:
        return None
    spans = _get_word_spans(text)
    if len(spans) < phrase_len * 2:
        return None
    # Quét: tìm vị trí k sao cho words[k:k+n] == words[k+n:k+2*n] (cụm lặp liền kề)
    k = 0
    while k <= len(words) - 2 * phrase_len:
        phrase1 = tuple(words[k : k + phrase_len])
        phrase2 = tuple(words[k + phrase_len : k + 2 * phrase_len])
        if phrase1 == phrase2:
            # Lặp liên tiếp: từ k đến k+2*phrase_len - 1
            start_char = spans[k][0]
            end_char = spans[k + 2 * phrase_len - 1][1]
            return _mark_span(text, start_char, end_char) + " (phrase repeated consecutively)"
        k += 1
    return None


def _get_repeated_pattern_location(text):
    """
    Phát hiện pattern ngắn (2–4 ký tự) lặp liên tiếp nhiều lần, ví dụ:
    'cacacacacacaca' (ca ca ca...) → bất thường.
    """
    # Regex: một chuỗi 2–4 ký tự bất kỳ, lặp lại >= 4 lần liên tiếp
    pattern = re.compile(r"(.{2,4})\1{3,}")
    m = pattern.search(text)
    if not m:
        return None
    return _mark_span(text, m.start(), m.end()) + " (short pattern repeated many times)"


def is_empty_or_nan(val):
    s = _normalize(val)
    if s == "":
        return True
    if isinstance(val, float) and pd.isna(val):
        return True
    if s.lower() in ("nan", "none", "null"):
        return True
    return False


def is_suspiciously_short(text, min_len=MIN_LEN_VALID):
    s = _normalize(text)
    return len(s) > 0 and len(s) <= min_len


def check_translation(text, row_index, segment_index=None):
    """
    Trả về list dict: [{"code": "repeated_chars", "location": "... <<<lỗi>>> ..."}, ...]
    location = chính chỗ lỗi + local words/chars xung quanh để inspect.
    """
    s = _normalize(text)

    if is_empty_or_nan(text):
        return [{"code": "empty_or_nan", "location": "(empty)"}]

    errors = []
    loc = _get_repeated_chars_location(s)
    if loc:
        errors.append({"code": "repeated_chars", "location": loc})
    loc = _get_repeated_diacritics_location(s)
    if loc:
        errors.append({"code": "repeated_diacritics", "location": loc})
    loc = _get_repeated_words_location(s)
    if loc:
        errors.append({"code": "repeated_words", "location": loc})
    loc = _get_repeated_phrase_location(s)
    if loc:
        errors.append({"code": "repeated_phrase", "location": loc})
    if is_suspiciously_short(s):
        errors.append({"code": "suspiciously_short", "location": "<<<" + s + ">>> (entire translation)"})
    loc = _get_repeated_pattern_location(s)
    if loc:
        errors.append({"code": "repeated_pattern", "location": loc})
    return errors


def main():
    csv_dir = Path(VAD_ASR_DIR)
    if not csv_dir.exists():
        print(f"Directory not found: {csv_dir}")
        return

    csv_files = sorted(csv_dir.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files in {csv_dir}")
        return

    all_issues = []
    files_without_column = []
    files_without_issues = []

    for path in csv_files:
        try:
            df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
        except Exception as e:
            print(f"Read error {path.name}: {e}")
            continue

        if TRANSLATION_COL not in df.columns:
            files_without_column.append(path.name)
            continue

        has_issue = False
        for idx, row in df.iterrows():
            trans = row.get(TRANSLATION_COL)
            seg_id = row.get("segment_index", idx)
            errs = check_translation(trans, idx, seg_id)
            if errs:
                has_issue = True
                # Mỗi lỗi: "code: location" (chỗ lỗi + context), gộp bằng " | "
                def safe(s):
                    return s.replace("\t", " ").replace("\n", " ").strip()
                location_parts = [f"{e['code']}: {safe(e['location'])}" for e in errs]
                snippet = " | ".join(location_parts)
                all_issues.append({
                    "file": path.name,
                    "row": idx,
                    "segment_index": seg_id,
                    "errors": [e["code"] for e in errs],
                    "snippet": snippet,
                })
        if not has_issue:
            files_without_issues.append(path.name)

    # In báo cáo
    print("=" * 70)
    print("BÁO CÁO KIỂM TRA CỘT TRANSLATION")
    print("=" * 70)
    print(f"Thư mục: {VAD_ASR_DIR}")
    print(f"Số file CSV: {len(csv_files)}")
    if files_without_column:
        print(f"\nFile không có cột '{TRANSLATION_COL}': {files_without_column}")
    print(f"\nTổng số dòng lỗi: {len(all_issues)}")
    print(f"Số file có ít nhất 1 lỗi: {len({x['file'] for x in all_issues})}")
    print(f"Số file không phát hiện lỗi: {len(files_without_issues)}")

    if not all_issues:
        print("\nKhông phát hiện lỗi nào.")
        return

    print("\n--- Chi tiết theo file ---")
    by_file = {}
    for x in all_issues:
        f = x["file"]
        if f not in by_file:
            by_file[f] = []
        by_file[f].append(x)

    for f in sorted(by_file.keys()):
        items = by_file[f]
        print(f"\n[{f}] {len(items)} lỗi")
        for x in items[:20]:  # Tối đa 20 dòng mỗi file
            print(f"  row={x['row']} segment_index={x['segment_index']} | {', '.join(x['errors'])}")
            print(f"    snippet: {x['snippet']}")
        if len(items) > 20:
            print(f"  ... và {len(items) - 20} dòng lỗi khác.")

    # Ghi file kết quả (tùy chọn)
    out_path = csv_dir / "translation_errors_report.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("file\trow\tsegment_index\terrors\tsnippet\n")
        for x in all_issues:
            f.write(f"{x['file']}\t{x['row']}\t{x['segment_index']}\t{';'.join(x['errors'])}\t{x['snippet']}\n")
    print(f"\nĐã ghi báo cáo chi tiết: {out_path}")


if __name__ == "__main__":
    main()
