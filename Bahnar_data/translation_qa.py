#!/usr/bin/env python3
"""
Unified QA script for Bahnar→Vietnamese translation outputs (CSV-focused).

Context: Sau bước dịch (Phase 5.1) bạn chỉ có CSV với cột nguồn và cột `Translation`.
JSON alignment chỉ xuất hiện sau bước align thủ công/LLM, nên QA trong pipeline này
được thiết kế để chỉ chạy trên CSV.

The script logs reports but does not raise on issues (pipeline-friendly).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# ------------------------- shared helpers -------------------------

def _norm(s: Any) -> str:
    if s is None:
        return ""
    return str(s).strip()


def _safe_one_line(s: str) -> str:
    return s.replace("\t", " ").replace("\n", " ").strip()


# ------------------------- CSV Translation error checks -------------------------

REPEAT_CHAR_LEN = 4
REPEAT_WORD_MIN = 3
MAX_REPEAT_DIACRITIC = 3
REPEAT_PHRASE_WORDS = 4
CONTEXT_CHARS = 35


def _mark_span(text: str, start: int, end: int, ctx_margin: int = CONTEXT_CHARS) -> str:
    ctx_start = max(0, start - ctx_margin)
    ctx_end = min(len(text), end + ctx_margin)
    ctx = text[ctx_start:ctx_end]
    err_start = start - ctx_start
    err_end = end - ctx_start
    return ctx[:err_start] + "<<<" + ctx[err_start:err_end] + ">>>" + ctx[err_end:]


def _get_repeated_chars_location(text: str, min_repeat: int = REPEAT_CHAR_LEN) -> str | None:
    pattern = re.compile(r"(.)\1{" + str(min_repeat - 1) + r",}")
    m = pattern.search(text)
    if not m:
        return None
    return _mark_span(text, m.start(), m.end())


def _get_repeated_diacritics_location(text: str, max_repeat: int = MAX_REPEAT_DIACRITIC) -> str | None:
    diacritic = re.compile(
        r"([a-zA-Zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩị"
        r"òóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ])\1{"
        + str(max_repeat - 1)
        + r",}",
        re.IGNORECASE,
    )
    m = diacritic.search(text)
    if not m:
        return None
    return _mark_span(text, m.start(), m.end())


def _get_word_spans(text: str):
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"\b(\S+)\b", text)]


def _get_repeated_words_location(text: str, min_repeat: int = REPEAT_WORD_MIN) -> str | None:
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


def _get_repeated_phrase_location(text: str, phrase_len: int = REPEAT_PHRASE_WORDS) -> str | None:
    words = re.findall(r"\b(\S+)\b", text)
    if len(words) < phrase_len * 2:
        return None
    spans = _get_word_spans(text)
    if len(spans) < phrase_len * 2:
        return None
    k = 0
    while k <= len(words) - 2 * phrase_len:
        phrase1 = tuple(words[k : k + phrase_len])
        phrase2 = tuple(words[k + phrase_len : k + 2 * phrase_len])
        if phrase1 == phrase2:
            start_char = spans[k][0]
            end_char = spans[k + 2 * phrase_len - 1][1]
            return _mark_span(text, start_char, end_char) + " (phrase repeated consecutively)"
        k += 1
    return None


def _get_repeated_pattern_location(text: str) -> str | None:
    pattern = re.compile(r"(.{2,4})\1{3,}")
    m = pattern.search(text)
    if not m:
        return None
    return _mark_span(text, m.start(), m.end()) + " (short pattern repeated many times)"


def _is_empty_or_nan_like(val: Any) -> bool:
    s = _norm(val)
    if s == "":
        return True
    if s.lower() in ("nan", "none", "null"):
        return True
    return False


def _is_suspiciously_short(text: str, min_len: int = 2) -> bool:
    s = _norm(text)
    return len(s) > 0 and len(s) <= min_len


def check_translation_artifacts(text: Any) -> list[dict[str, str]]:
    s = _norm(text)
    if _is_empty_or_nan_like(text):
        return [{"code": "empty_or_nan", "location": "(empty)"}]

    errors: list[dict[str, str]] = []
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
    if _is_suspiciously_short(s):
        errors.append({"code": "suspiciously_short", "location": f"<<<{s}>>> (entire translation)"})
    loc = _get_repeated_pattern_location(s)
    if loc:
        errors.append({"code": "repeated_pattern", "location": loc})
    return errors


# ------------------------- Ratio checks (CSV + JSON) -------------------------

@dataclass
class RatioThresholds:
    min_char_ratio: float = 0.6
    max_char_ratio: float = 1.66
    min_word_ratio: float = 0.6
    max_word_ratio: float = 1.66


def analyze_ratio(src: Any, tgt: Any, th: RatioThresholds) -> dict[str, Any] | None:
    src_s = _norm(src)
    tgt_s = _norm(tgt)
    issues: list[str] = []

    if not tgt_s:
        issues.append("empty_translation")
    if not src_s:
        issues.append("empty_source")

    char_ratio: float | None = None
    word_ratio: float | None = None

    if src_s:
        lb = len(src_s)
        lv = len(tgt_s)
        if lb > 0:
            char_ratio = lv / lb
            if lv == 0:
                issues.append("char_ratio_zero")
            else:
                if char_ratio < th.min_char_ratio:
                    issues.append(f"char_ratio_too_small({char_ratio:.2f})")
                if char_ratio > th.max_char_ratio:
                    issues.append(f"char_ratio_too_large({char_ratio:.2f})")

        src_words = src_s.split()
        tgt_words = tgt_s.split()
        if len(src_words) > 0:
            word_ratio = (len(tgt_words) / len(src_words)) if len(src_words) else None
            if len(tgt_words) == 0:
                issues.append("word_ratio_zero")
            else:
                if word_ratio is not None and word_ratio < th.min_word_ratio:
                    issues.append(f"word_ratio_too_small({word_ratio:.2f})")
                if word_ratio is not None and word_ratio > th.max_word_ratio:
                    issues.append(f"word_ratio_too_large({word_ratio:.2f})")

    if not issues:
        return None
    return {
        "issues": issues,
        "src_len": len(src_s),
        "tgt_len": len(tgt_s),
        "char_ratio": char_ratio,
        "word_ratio": word_ratio,
        "src_snippet": src_s[:80] + ("..." if len(src_s) > 80 else ""),
        "tgt_snippet": tgt_s[:80] + ("..." if len(tgt_s) > 80 else ""),
    }


# ------------------------- CSV runner -------------------------

def run_csv_qa(
    csv_dir: str,
    src_col: str,
    tgt_col: str,
    th: RatioThresholds,
    output_dir: str | None = None,
) -> dict[str, Any]:
    try:
        import pandas as pd  # local import to avoid hard dependency when only running JSON QA
    except Exception as exc:
        print(f"❌ Cannot import pandas, skip CSV QA: {exc}")
        return {"mode": "csv", "skipped": True, "reason": "pandas_missing"}

    base = Path(csv_dir)
    if not base.exists():
        print(f"Directory not found: {base}")
        return {"mode": "csv", "skipped": True, "reason": "dir_missing"}

    csv_files = sorted([p for p in base.glob("*.csv") if p.is_file()])
    if not csv_files:
        print(f"No CSV files in {base}")
        return {"mode": "csv", "skipped": True, "reason": "no_files"}

    out_dir = Path(output_dir) if output_dir else base
    out_dir.mkdir(parents=True, exist_ok=True)

    artifact_issues: list[dict[str, Any]] = []
    ratio_issues: list[dict[str, Any]] = []
    files_without_col: list[str] = []

    for path in csv_files:
        try:
            df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
        except Exception as e:
            print(f"Read error {path.name}: {e}")
            continue

        if tgt_col not in df.columns or src_col not in df.columns:
            files_without_col.append(path.name)
            continue

        for idx, row in df.iterrows():
            seg_id = row.get("segment_index", idx)
            src = row.get(src_col)
            tgt = row.get(tgt_col)

            errs = check_translation_artifacts(tgt)
            if errs:
                loc_parts = [f"{e['code']}: {_safe_one_line(e['location'])}" for e in errs]
                artifact_issues.append(
                    {
                        "file": path.name,
                        "row": idx,
                        "segment_index": seg_id,
                        "errors": [e["code"] for e in errs],
                        "snippet": " | ".join(loc_parts),
                    }
                )

            r = analyze_ratio(src, tgt, th)
            if r:
                ratio_issues.append(
                    {
                        "file": path.name,
                        "row": idx,
                        "segment_index": seg_id,
                        "issues": ";".join(r["issues"]),
                        "src_len": r["src_len"],
                        "tgt_len": r["tgt_len"],
                        "char_ratio": "" if r["char_ratio"] is None else f"{r['char_ratio']:.2f}",
                        "word_ratio": "" if r["word_ratio"] is None else f"{r['word_ratio']:.2f}",
                        "src_snippet": r["src_snippet"],
                        "tgt_snippet": r["tgt_snippet"],
                    }
                )

    # Summary logs
    print("=" * 70)
    print("TRANSLATION QA (CSV)")
    print("=" * 70)
    print(f"Dir: {base}")
    print(f"CSV files: {len(csv_files)}")
    if files_without_col:
        print(f"Missing columns in files: {files_without_col}")
    print(f"Artifact issues (empty/repetition/short): {len(artifact_issues)}")
    print(f"Ratio issues (len mismatch): {len(ratio_issues)}")

    # Write reports
    art_path = out_dir / "translation_artifacts_report.tsv"
    with open(art_path, "w", encoding="utf-8") as f:
        f.write("file\trow\tsegment_index\terrors\tsnippet\n")
        for x in artifact_issues:
            f.write(
                f"{x['file']}\t{x['row']}\t{x['segment_index']}\t{';'.join(x['errors'])}\t{_safe_one_line(x['snippet'])}\n"
            )

    ratio_path = out_dir / "translation_ratio_report.tsv"
    with open(ratio_path, "w", encoding="utf-8") as f:
        f.write("file\trow\tsegment_index\tissues\tsrc_len\ttgt_len\tchar_ratio\tword_ratio\tsrc_snippet\ttgt_snippet\n")
        for x in ratio_issues:
            f.write(
                f"{x['file']}\t{x['row']}\t{x['segment_index']}\t{x['issues']}\t{x['src_len']}\t{x['tgt_len']}\t"
                f"{x['char_ratio']}\t{x['word_ratio']}\t{_safe_one_line(x['src_snippet'])}\t{_safe_one_line(x['tgt_snippet'])}\n"
            )

    print(f"Wrote: {art_path}")
    print(f"Wrote: {ratio_path}")

    return {
        "mode": "csv",
        "csv_files": len(csv_files),
        "artifact_issues": len(artifact_issues),
        "ratio_issues": len(ratio_issues),
        "files_missing_columns": files_without_col,
        "artifact_report": str(art_path),
        "ratio_report": str(ratio_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Unified translation QA for CSV outputs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=["csv"], default="csv")

    # CSV options
    parser.add_argument("--csv-dir", default="", help="Directory containing translated CSV files")
    parser.add_argument("--src-col", default="transcript", help="Source column name (Bahnar)")
    parser.add_argument("--tgt-col", default="Translation", help="Target column name (Vietnamese)")

    # Thresholds
    parser.add_argument("--min-char-ratio", type=float, default=0.6)
    parser.add_argument("--max-char-ratio", type=float, default=1.66)
    parser.add_argument("--min-word-ratio", type=float, default=0.6)
    parser.add_argument("--max-word-ratio", type=float, default=1.66)

    parser.add_argument("--output-dir", default="", help="Where to write reports (default: input dir)")
    args = parser.parse_args()

    th = RatioThresholds(
        min_char_ratio=args.min_char_ratio,
        max_char_ratio=args.max_char_ratio,
        min_word_ratio=args.min_word_ratio,
        max_word_ratio=args.max_word_ratio,
    )
    out_dir = args.output_dir or None

    stats: dict[str, Any] = {"mode": args.mode}

    if args.mode == "csv":
        if not args.csv_dir:
            print("⚠️  --csv-dir is empty, skip CSV QA")
        else:
            stats["csv"] = run_csv_qa(
                csv_dir=args.csv_dir,
                src_col=args.src_col,
                tgt_col=args.tgt_col,
                th=th,
                output_dir=out_dir,
            )

    print(f"Stats: {stats}")


if __name__ == "__main__":
    main()

