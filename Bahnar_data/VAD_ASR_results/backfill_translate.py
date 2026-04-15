#!/usr/bin/env python3
"""
Backfill cột Translation trong CSV từ trường vietnamese_translation trong JSON align.

Nguồn (tự suy ra theo DATE_TAG):
- JSON: Bahnar_data/Align_result_json/Temp_results/align_<DATE_TAG>/<base>.json
- CSV:  Bahnar_data/VAD_ASR_results/Translate/vad_asr_output_merged_silence5s_tokens512_<DATE_TAG>/<base>.csv

Match bằng start/end thời gian:
- JSON:  item["start"], item["end"]
- CSV:   cột start_s, end_s (hoặc start, end nếu chưa có *_s)

Trước khi ghi CSV: nếu có **≥2 phần tử cùng (start,end)**, chỉ khi **hai dict đó có cùng số key**
(ví dụ cùng 5 key) mới so fuzzy ``vietnamese_translation`` (difflib); có cặp **<**
``JSON_BACKFILL_DUP_FUZZY_THRESHOLD`` (mặc định 90) → **không** ghi CSV (``[SKIP]``).
Khác số key giữa hai bản trùng thời gian → **không** áp fuzzy (bỏ qua kiểm tra nội dung cho cặp đó).

Log: lỗi/skip từng file + ``[SUMMARY]`` sau backfill; gộp train: ``[OK]`` + ``[AGGREGATE]``;
nếu ``dedup_removed > 0`` thêm ``[DEDUP]`` (file CSV của bản bị loại, ví dụ cặp trùng + số lần/file).
- Segment thiếu `vietnamese_translation` append vào:
  `.../VAD_ASR_results/Translate/.../missing_vietnamese_translation.log`

Sau khi backfill xong:
- Gom tất cả `*.csv` trong CSV_DIR thành 1 file train CSV (dedup theo cặp Bahnar-Việt)
  và lưu vào `Bahnar_data/T2TT_bdq-vie/bahnarvie_text/`
- Lọc dòng cuối trước khi gộp train (bật/tắt và ngưỡng ký tự: xem
  `AGGREGATE_DROP_LAST_ROW_IF_SHORT_TRANSLATION`, `AGGREGATE_TAIL_TRANSLATION_MIN_CHARS` ở đầu file):
  nếu Translation dòng cuối (chuỗi, sau strip) ngắn hơn ngưỡng thì bỏ qua dòng cuối đó.
  Lý do: các câu cuối ngắn thường là câu chào lặp lại (chỉ ảnh hưởng bước gộp, không sửa CSV gốc).
- **Dòng kề cụm tâm lỗi:** các dòng lỗi **liên tiếp** được gom một cụm ``[a..b]``, rồi bỏ thêm
  ``radius`` dòng mỗi phía (``AGGREGATE_BAD_ROW_NEIGHBOR_RADIUS``). Vd. dòng 2–3 lỗi, ``radius=1``
  → bỏ 1–4; một tâm lỗi dòng 3 → bỏ 2–4. Tắt bằng ``AGGREGATE_DROP_NEIGHBORS_AROUND_BAD_ROW = False``.
- Tên file output lấy theo tên folder CSV_DIR nhưng đổi `vad_asr_output` → `text`
  (ví dụ: `vad_asr_output_..._03_03_2026` → `text_..._03_03_2026.csv`)

Cách dùng:
    cd S2T/Bahnar_data
    python VAD_ASR_results/backfill_translate.py                    # quét toàn bộ
    python VAD_ASR_results/backfill_translate.py 162-BANA.json      # chỉ 1 file
"""

import argparse
import difflib
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# ===================== CONFIG =====================
# Chỉ đổi mã ngày nếu cần
DATE_TAG = "08_04_2026"

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

JSON_DIR = os.path.join(BASE_DIR, "Align_result_json", "Translate_results", f"align_{DATE_TAG}")
CSV_DIR = os.path.join(
    BASE_DIR,
    "VAD_ASR_results",
    "Translate",
    f"vad_asr_output_merged_silence5.0s_tokens512_{DATE_TAG}",
)

# Nơi xuất file train text tổng hợp
TEXT_OUT_DIR = os.path.join(BASE_DIR, "T2TT_bdq-vie", "bahnarvie_text")

TRAIN_COL_BA = "Tiếng Bahnar"
TRAIN_COL_VI = "Tiếng Việt"
TRAIN_COL_EN = "Tiếng Anh"
# Cột nội bộ khi gộp train (không ghi ra file text cuối)
_AGG_SOURCE_CSV = "_agg_source_csv"
AGGREGATE_DEDUP_LOG_MAX_PAIR_EXAMPLES = 5

# --- Gộp train: lọc dòng cuối (chỉ bước aggregate, không sửa CSV nguồn) ---
# Lý do: câu cuối ngắn thường là câu chào lặp lại.
AGGREGATE_DROP_LAST_ROW_IF_SHORT_TRANSLATION = False
AGGREGATE_TAIL_TRANSLATION_MIN_CHARS = 220

# Gộp train: mỗi dòng “tâm lỗi” (không đủ transcript+Translation) → bỏ thêm dòng láng giềng trong cùng CSV
AGGREGATE_DROP_NEIGHBORS_AROUND_BAD_ROW = True
AGGREGATE_BAD_ROW_NEIGHBOR_RADIUS = 1  # mỗi bên (radius=1 → 1 dòng trước + 1 dòng sau)

# Trước ghi CSV: trùng (start,end) và hai dict cùng số key → fuzzy vi (difflib) phải ≥ ngưỡng
JSON_BACKFILL_DUP_FUZZY_THRESHOLD = 90.0


def _drop_last_row_if_translation_too_short(
    df: pd.DataFrame, *, min_chars: int
) -> tuple[pd.DataFrame, int]:
    """
    Nếu dòng cuối có Translation là chuỗi và len(strip) < min_chars thì bỏ dòng cuối.
    Trả về (df_mới, số_dòng_đã_bỏ). Thống kê tổng hợp in ở aggregate_csv_to_train_file.
    """
    if len(df) == 0:
        return df, 0
    vi = df.iloc[-1]["Translation"]
    if not isinstance(vi, str):
        return df, 0
    text = vi.strip()
    if len(text) >= min_chars:
        return df, 0
    return df.iloc[:-1].reset_index(drop=True), 1


def _exclude_mask_around_bad_row_clusters(
    intrinsic_bad: list[bool],
    *,
    drop_neighbors: bool,
    radius: int,
) -> list[bool]:
    """
    ``intrinsic_bad[i]`` = dòng i là tâm lỗi (không đủ transcript + Translation).

    - ``drop_neighbors`` False hoặc ``radius < 0``: chỉ loại đúng các dòng tâm lỗi.
    - Ngược lại: gom các chỉ số **liên tiếp** True thành cụm ``[a..b]``, rồi loại mọi
      ``j`` với ``a - radius <= j <= b + radius`` (clamp trong ``[0..n-1]``).

    Tương đương union ``(i±radius)`` quanh từng tâm; với nhiều tâm kề nhau không bị sót.
    Ví dụ 5 dòng, tâm lỗi 2 và 3 (1-based), ``radius=1`` → bỏ dòng 1–4, giữ 5.
    """
    n = len(intrinsic_bad)
    exclude = [False] * n
    if not drop_neighbors or radius < 0:
        for i in range(n):
            if intrinsic_bad[i]:
                exclude[i] = True
        return exclude

    i = 0
    while i < n:
        if not intrinsic_bad[i]:
            i += 1
            continue
        a = i
        while i < n and intrinsic_bad[i]:
            i += 1
        b = i - 1
        lo = max(0, a - radius)
        hi = min(n - 1, b + radius)
        for j in range(lo, hi + 1):
            exclude[j] = True
    return exclude


def _fuzzy_string_ratio(a: str, b: str) -> float:
    """Tỉ lệ 0..100 (difflib.SequenceMatcher), dùng so ``vietnamese_translation``."""
    if a == b:
        return 100.0
    if not a and not b:
        return 100.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio() * 100.0


def validate_json_align_duplicates_before_backfill(
    items: List[Any],
    *,
    basename: str,
    fuzzy_threshold: float = JSON_BACKFILL_DUP_FUZZY_THRESHOLD,
) -> Tuple[bool, List[str]]:
    """
    Nhóm theo ``(start, end)``; nếu >1 phần tử cùng cặp thời gian, với **mỗi cặp** hai dict:
    chỉ khi ``len(keys)`` **bằng nhau** mới so fuzzy ``vietnamese_translation``;
    có cặp fuzzy < ``fuzzy_threshold`` → ``allowed=False``.
    Hai dict trùng thời gian nhưng khác số key → không so fuzzy (ghi log, không chặn vì cặp đó).
    """
    msgs: List[str] = []

    by_se: dict[tuple[float, float], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        try:
            start = float(it.get("start"))
            end = float(it.get("end"))
        except (TypeError, ValueError):
            continue
        by_se[(start, end)].append((idx, it))

    allowed = True
    for se, group in sorted(by_se.items(), key=lambda x: (x[0][0], x[0][1])):
        if len(group) < 2:
            continue
        idxs = [g[0] for g in group]
        msgs.append(f"{basename}: trùng (start,end)={se} tại index {idxs}")
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                d_i, d_j = group[i][1], group[j][1]
                nk_i, nk_j = len(d_i.keys()), len(d_j.keys())
                if nk_i != nk_j:
                    msgs.append(
                        f"  → idx {group[i][0]} vs {group[j][0]}: khác số key ({nk_i} vs {nk_j}) "
                        f"— không so fuzzy nội dung"
                    )
                    continue
                vi_i = d_i.get("vietnamese_translation")
                vi_j = d_j.get("vietnamese_translation")
                si = vi_i.strip() if isinstance(vi_i, str) else ""
                sj = vi_j.strip() if isinstance(vi_j, str) else ""
                r = _fuzzy_string_ratio(si, sj)
                if r >= fuzzy_threshold:
                    msgs.append(
                        f"  → idx {group[i][0]} vs {group[j][0]}: cùng {nk_i} key, fuzzy vi={r:.1f}% "
                        f"(≥{fuzzy_threshold}; map CSV dùng bản xuất hiện sau trong JSON)"
                    )
                else:
                    msgs.append(
                        f"  → idx {group[i][0]} vs {group[j][0]}: cùng {nk_i} key, fuzzy vi={r:.1f}% "
                        f"(<{fuzzy_threshold} — mâu thuẫn nội dung, không ghi CSV)"
                    )
                    allowed = False

    return allowed, msgs


def _snip_for_log(s: str, max_len: int = 72) -> str:
    t = s.replace("\n", " ").strip()
    return (t[: max_len - 1] + "…") if len(t) > max_len else t


def _log_aggregate_dedup_details(
    work_df: pd.DataFrame,
    *,
    dedup_removed: int,
    max_pair_examples: int = AGGREGATE_DEDUP_LOG_MAX_PAIR_EXAMPLES,
) -> dict[str, Any]:
    """
    ``work_df`` có cột ``_AGG_SOURCE_CSV`` (tên file CSV nguồn từng dòng).
    In chi tiết dedup theo cặp (Tiếng Bahnar, Tiếng Việt).
    """
    if dedup_removed <= 0:
        return {}

    removed = work_df[
        work_df.duplicated(subset=[TRAIN_COL_BA, TRAIN_COL_VI], keep="first")
    ]
    by_file_dropped = removed[_AGG_SOURCE_CSV].value_counts().to_dict()

    print(
        "[DEDUP] Trùng cặp = cùng nội dung (sau strip) ở hai cột "
        f"«{TRAIN_COL_BA}» + «{TRAIN_COL_VI}»; giữ một dòng — "
        "bản giữ là lần gặp đầu theo thứ tự duyệt (tên file CSV A→Z, rồi thứ tự dòng trong file)."
    )
    print(
        f"[DEDUP] Đã bỏ {dedup_removed} dòng trùng; "
        f"theo file CSV của các **bản bị loại** (không phải file giữ bản đầu): {by_file_dropped}"
    )

    grp = work_df.groupby([TRAIN_COL_BA, TRAIN_COL_VI], sort=False)
    pair_stats: list[tuple[int, str, str, dict[str, int]]] = []
    for (ba, vi), g in grp:
        n = len(g)
        if n < 2:
            continue
        pair_stats.append((n, ba, vi, dict(Counter(g[_AGG_SOURCE_CSV].astype(str)))))

    pair_stats.sort(key=lambda x: -x[0])
    n_show = min(max_pair_examples, len(pair_stats))
    for i, (n, ba, vi, per_file) in enumerate(pair_stats[:max_pair_examples], start=1):
        parts = ", ".join(
            f"{fn}×{cnt}"
            for fn, cnt in sorted(per_file.items(), key=lambda x: -x[1])
        )
        print(
            f"[DEDUP] Ví dụ cặp trùng {i}/{n_show} (lặp {n} lần tổng): "
            f"Bahnar «{_snip_for_log(ba)}» | Việt «{_snip_for_log(vi)}» | theo file: {parts}"
        )

    return {
        "dedup_removed_by_dropped_row_source_file": by_file_dropped,
        "dedup_distinct_duplicate_pairs": len(pair_stats),
    }


def load_csv_df(base: str) -> pd.DataFrame | None:
    """
    Từ base name (không .json), tìm file CSV tương ứng:
        <base>.csv hoặc <base.lower()>.csv
    Chuẩn hoá cột start_s, end_s.
    """
    candidates = [
        os.path.join(CSV_DIR, f"{base}.csv"),
        os.path.join(CSV_DIR, f"{base.lower()}.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
            except Exception as e:
                print(f"[CSV ERROR] đọc {os.path.basename(path)}: {e}")
                return None

            # Chuẩn hoá cột thời gian
            if "start_s" not in df.columns and "start" in df.columns:
                df["start_s"] = pd.to_numeric(df["start"], errors="coerce")
            else:
                df["start_s"] = pd.to_numeric(df.get("start_s"), errors="coerce")

            if "end_s" not in df.columns and "end" in df.columns:
                df["end_s"] = pd.to_numeric(df["end"], errors="coerce")
            else:
                df["end_s"] = pd.to_numeric(df.get("end_s"), errors="coerce")

            df = df.dropna(subset=["start_s", "end_s"])

            # Đảm bảo có cột Translation (kiểu chuỗi; CSV rỗng hay bị infer float64 →
            # df.at[..., "Translation"] = '' gây FutureWarning)
            if "Translation" not in df.columns:
                df["Translation"] = ""
            df["Translation"] = df["Translation"].map(
                lambda v: "" if pd.isna(v) else str(v)
            )

            return df

    print(f"[CSV MISSING] không tìm thấy CSV cho base={base}")
    return None


def build_json_map(items: List[Dict[str, Any]]) -> Dict[tuple, str]:
    """
    Tạo map (start, end) -> vietnamese_translation từ JSON.
    Bao gồm cả các entry có vietnamese_translation rỗng/null để ghi đè toàn bộ.
    """
    mapping: Dict[tuple, str] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            start = float(it.get("start"))
            end = float(it.get("end"))
        except (TypeError, ValueError):
            continue

        vt = it.get("vietnamese_translation")
        mapping[(start, end)] = vt.strip() if isinstance(vt, str) else ""
    return mapping


def backfill_one(json_path: str) -> Optional[Dict[str, Any]]:
    """
    Trả về dict {name, matched, total} khi đọc được CSV và chạy xong vòng match;
    None nếu bỏ qua/lỗi (đã in log lỗi). Không in [DONE] từng file — gom ở main.
    """
    name = os.path.basename(json_path)
    base, _ = os.path.splitext(name)

    # Đọc JSON
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data: Any = json.load(f)
    except Exception as e:
        print(f"[SKIP] {name} (read/parse error: {e})")
        return None

    if not isinstance(data, list):
        print(f"[SKIP] {name} (not a list JSON)")
        return None

    ok_json_dup, dup_lines = validate_json_align_duplicates_before_backfill(
        data, basename=name, fuzzy_threshold=JSON_BACKFILL_DUP_FUZZY_THRESHOLD
    )
    for line in dup_lines:
        print(f"[JSON CHECK] {line}")
    if not ok_json_dup:
        print(
            f"[SKIP] {name}: không qua [JSON CHECK] — fuzzy vietnamese_translation trên cặp trùng "
            f"(start,end) cùng số key < {JSON_BACKFILL_DUP_FUZZY_THRESHOLD}."
        )
        return None

    # Log các segment thiếu vietnamese_translation (chỉ log khi có lỗi)
    empty_items = []
    for it in data:
        if not isinstance(it, dict):
            continue
        vt = it.get("vietnamese_translation")
        if not isinstance(vt, str) or not vt.strip():
            empty_items.append(
                {
                    "id": it.get("id"),
                    "start": it.get("start"),
                    "end": it.get("end"),
                }
            )

    mapping = build_json_map(data)
    if not mapping:
        print(f"[WARN] {name}: không có vietnamese_translation nào hợp lệ")
        return None

    df = load_csv_df(base)
    if df is None:
        return None

    # Áp dụng mapping: match EXACT start_s == start, end_s == end, luôn ghi đè
    matched_rows = 0
    total_rows = len(df)

    for idx, row in df.iterrows():
        try:
            key = (float(row["start_s"]), float(row["end_s"]))
        except (TypeError, ValueError):
            continue

        if key not in mapping:
            continue

        df.at[idx, "Translation"] = mapping[key]
        matched_rows += 1

    # Ghi đè CSV khi có ít nhất 1 dòng match
    if matched_rows > 0:
        # Lấy đúng path đã load
        out_candidates = [
            os.path.join(CSV_DIR, f"{base}.csv"),
            os.path.join(CSV_DIR, f"{base.lower()}.csv"),
        ]
        out_path = next((p for p in out_candidates if os.path.exists(p)), None)
        if out_path is None:
            print(f"[INTERNAL] mất path CSV cho base={base}")
            return None

        try:
            df.to_csv(out_path, index=False)
        except Exception as e:
            print(f"[ERROR] ghi CSV {os.path.basename(out_path)}: {e}")
            return None

    # Ghi log lỗi vào folder CSV_DIR nếu có đoạn vietnamese_translation rỗng
    if empty_items:
        log_path = os.path.join(CSV_DIR, "missing_vietnamese_translation.log")
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{name}] {len(empty_items)} segment(s) thiếu vietnamese_translation\n")
                for it in empty_items:
                    f.write(
                        f"  - id={it['id']} start={it['start']} end={it['end']}\n"
                    )
        except Exception as e:
            print(f"[LOG ERROR] không ghi được log {log_path}: {e}")

    return {"name": name, "matched": matched_rows, "total": total_rows}


def build_text_output_path() -> str:
    """
    Tạo tên file output trong TEXT_OUT_DIR dựa theo tên folder CSV_DIR.
    Yêu cầu: giống pattern CSV_DIR nhưng thay 'vad_asr_output' -> 'text'.
    """
    folder_name = os.path.basename(os.path.normpath(CSV_DIR))
    if "vad_asr_output" in folder_name:
        out_name = folder_name.replace("vad_asr_output", "text")
    else:
        out_name = f"text_{folder_name}"
    return os.path.join(TEXT_OUT_DIR, f"{out_name}.csv")


def aggregate_csv_to_train_file(
    output_csv: str,
    *,
    drop_last_row_short_translation: bool = AGGREGATE_DROP_LAST_ROW_IF_SHORT_TRANSLATION,
    tail_translation_min_chars: int = AGGREGATE_TAIL_TRANSLATION_MIN_CHARS,
    drop_neighbors_around_bad_row: bool = AGGREGATE_DROP_NEIGHBORS_AROUND_BAD_ROW,
    bad_row_neighbor_radius: int = AGGREGATE_BAD_ROW_NEIGHBOR_RADIUS,
) -> dict[str, Any]:
    """
    Gom tất cả *.csv trong CSV_DIR thành một file train CSV:
      Tiếng Bahnar, Tiếng Việt, Tiếng Anh

    Map:
      - Bahnar  <- transcript
      - Việt    <- Translation  (đã backfill)
      - Anh     <- rỗng

    drop_last_row_short_translation / tail_translation_min_chars: mặc định lấy từ
      AGGREGATE_DROP_LAST_ROW_IF_SHORT_TRANSLATION và AGGREGATE_TAIL_TRANSLATION_MIN_CHARS.
    drop_neighbors_around_bad_row / bad_row_neighbor_radius: bỏ dòng kề mỗi “tâm lỗi” (cùng file).
    """
    if not os.path.isdir(CSV_DIR):
        raise ValueError(f"CSV_DIR không tồn tại: {CSV_DIR}")
    os.makedirs(TEXT_OUT_DIR, exist_ok=True)

    csv_files = sorted(
        [
            os.path.join(CSV_DIR, f)
            for f in os.listdir(CSV_DIR)
            if f.lower().endswith(".csv")
        ]
    )
    if not csv_files:
        print(f"[WARN] Không có *.csv trong {CSV_DIR}")
        return {"files": 0, "rows_written": 0}

    rows: List[dict[str, Any]] = []
    rows_source = 0
    # Tâm lỗi: không đủ transcript+Translation; tách loại để log
    empty_both_columns = 0
    empty_transcript_only = 0
    empty_translation_only = 0
    # Dòng vốn đủ 2 cột nhưng bị bỏ vì kề một dòng tâm lỗi
    dropped_neighbor_of_bad = 0
    dropped_tail_short = 0
    files_used = 0

    for path in csv_files:
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"[SKIP] đọc lỗi {os.path.basename(path)}: {e}")
            continue

        if "transcript" not in df.columns or "Translation" not in df.columns:
            print(
                f"[SKIP] {os.path.basename(path)} thiếu cột transcript/Translation "
                f"(cols={list(df.columns)})"
            )
            continue

        files_used += 1
        if drop_last_row_short_translation:
            df, n_drop = _drop_last_row_if_translation_too_short(
                df,
                min_chars=tail_translation_min_chars,
            )
            dropped_tail_short += n_drop

        rows_source += len(df)

        states: List[dict[str, Any]] = []
        for _, r in df.iterrows():
            ba = r.get("transcript")
            vi = r.get("Translation")
            ba_ok = isinstance(ba, str) and bool(ba.strip())
            vi_ok = isinstance(vi, str) and bool(vi.strip())
            ok = ba_ok and vi_ok
            if not ba_ok and not vi_ok:
                kind = "both"
            elif not ba_ok:
                kind = "trans_only"
            elif not vi_ok:
                kind = "vi_only"
            else:
                kind = "ok"
            states.append({"ok": ok, "kind": kind, "ba": ba, "vi": vi})

        n = len(states)
        intrinsic_bad = [not s["ok"] for s in states]
        exclude = _exclude_mask_around_bad_row_clusters(
            intrinsic_bad,
            drop_neighbors=drop_neighbors_around_bad_row,
            radius=bad_row_neighbor_radius,
        )

        for pos, s in enumerate(states):
            if exclude[pos]:
                if intrinsic_bad[pos]:
                    if s["kind"] == "both":
                        empty_both_columns += 1
                    elif s["kind"] == "trans_only":
                        empty_transcript_only += 1
                    elif s["kind"] == "vi_only":
                        empty_translation_only += 1
                elif s["ok"]:
                    dropped_neighbor_of_bad += 1
                continue
            ba = s["ba"]
            vi = s["vi"]
            rows.append(
                {
                    TRAIN_COL_BA: str(ba).strip(),
                    TRAIN_COL_VI: str(vi).strip(),
                    TRAIN_COL_EN: "",
                    _AGG_SOURCE_CSV: os.path.basename(path),
                }
            )

    if not rows:
        print("[WARN] Không có dòng hợp lệ (transcript + Translation) để ghi file train.")
        intrinsic_total = (
            empty_both_columns + empty_transcript_only + empty_translation_only
        )
        base = {
            "files": len(csv_files),
            "files_used": files_used,
            "rows_written": 0,
            "rows_source": rows_source,
            "empty_both_columns": empty_both_columns,
            "empty_transcript_only": empty_transcript_only,
            "empty_translation_only": empty_translation_only,
            "empty_skipped_total": intrinsic_total,
            "dropped_neighbor_of_bad": dropped_neighbor_of_bad,
            "dropped_tail_short": dropped_tail_short,
            "rows_before_dedup": 0,
            "dedup_removed": 0,
        }
        neigh_part = (
            f", bỏ dòng kề tâm lỗi={dropped_neighbor_of_bad}"
            if drop_neighbors_around_bad_row and bad_row_neighbor_radius >= 0
            else ""
        )
        print(
            f"[AGGREGATE] Nguồn {rows_source} dòng CSV ({files_used} file): "
            f"tâm lỗi — rỗng cả hai={empty_both_columns}, "
            f"chỉ transcript rỗng={empty_transcript_only}, "
            f"chỉ Translation rỗng={empty_translation_only} (tổng tâm={intrinsic_total})"
            + neigh_part
            + (
                f", bỏ dòng cuối ngắn={dropped_tail_short}"
                if drop_last_row_short_translation
                else ""
            )
        )
        return base

    rows_before_dedup = len(rows)
    work_df = pd.DataFrame(rows)
    out_df = work_df.drop_duplicates(subset=[TRAIN_COL_BA, TRAIN_COL_VI]).reset_index(
        drop=True
    )
    dedup_removed = rows_before_dedup - len(out_df)
    out_df = out_df.drop(columns=[_AGG_SOURCE_CSV], errors="ignore")

    out_df.to_csv(output_csv, index=False)
    rows_out = len(out_df)
    dropped_total = rows_source - rows_out
    pct = (100.0 * dropped_total / rows_source) if rows_source else 0.0

    empty_skipped = empty_both_columns + empty_transcript_only + empty_translation_only
    excluded_pre_dedup = empty_skipped + dropped_neighbor_of_bad

    neigh_part = (
        f", bỏ dòng kề tâm lỗi (vốn đủ 2 cột)={dropped_neighbor_of_bad}"
        if drop_neighbors_around_bad_row and bad_row_neighbor_radius >= 0
        else ""
    )

    print(f"[OK] Wrote train CSV: {output_csv}  (rows={rows_out})")
    print(
        f"[AGGREGATE] Nguồn {rows_source} dòng CSV ({files_used} file) → "
        f"tâm lỗi — rỗng cả hai={empty_both_columns}, "
        f"chỉ transcript rỗng={empty_transcript_only}, "
        f"chỉ Translation rỗng={empty_translation_only} (tổng tâm={empty_skipped})"
        + neigh_part
        + (
            f", bỏ dòng cuối ngắn={dropped_tail_short}"
            if drop_last_row_short_translation
            else ""
        )
        + f"; trước dedup={rows_before_dedup}, dedup trùng cặp={dedup_removed}, ra file={rows_out}; "
        f"bỏ trước dedup (tâm+kề)={excluded_pre_dedup}, tổng bỏ so với nguồn={dropped_total} ({pct:.2f}%)"
    )

    dedup_log_extra = _log_aggregate_dedup_details(
        work_df, dedup_removed=dedup_removed
    )

    result: dict[str, Any] = {
        "files": len(csv_files),
        "files_used": files_used,
        "rows_written": rows_out,
        "rows_source": rows_source,
        "empty_both_columns": empty_both_columns,
        "empty_transcript_only": empty_transcript_only,
        "empty_translation_only": empty_translation_only,
        "empty_skipped_total": empty_skipped,
        "dropped_neighbor_of_bad": dropped_neighbor_of_bad,
        "excluded_pre_dedup": excluded_pre_dedup,
        "dropped_tail_short": dropped_tail_short,
        "rows_before_dedup": rows_before_dedup,
        "dedup_removed": dedup_removed,
        "dropped_total_vs_source": dropped_total,
        "drop_rate_pct": round(pct, 4),
        "skipped_empty_transcript": empty_both_columns + empty_transcript_only,
        "skipped_empty_translation": empty_translation_only,
    }
    result.update(dedup_log_extra)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Backfill Translation trong *.csv từ JSON align, rồi gộp train CSV."
    )
    parser.add_argument(
        "json_file",
        nargs="?",
        default=None,
        help="Chỉ xử lý một file JSON (tên trong JSON_DIR hoặc đường dẫn tuyệt đối). Không gộp train.",
    )
    args = parser.parse_args()

    if not os.path.isdir(JSON_DIR):
        print(f"JSON dir not found: {JSON_DIR}")
        return

    # Nếu user chỉ định 1 file JSON
    if args.json_file:
        path = args.json_file
        if not os.path.isabs(path):
            path = os.path.join(JSON_DIR, path)
        if not os.path.exists(path):
            print(f"File not found: {path}")
            return
        r = backfill_one(path)
        if r is not None:
            print(
                f"[SUMMARY] {r['name']}: {r['matched']} / {r['total']} dòng ghi đè Translation"
            )
        return

    # Ngược lại: quét toàn bộ *.json trong JSON_DIR
    from glob import glob

    json_files = sorted(glob(os.path.join(JSON_DIR, "*.json")))
    if not json_files:
        print(f"No json files in {JSON_DIR}")
        return

    results: List[Dict[str, Any]] = []
    for path in json_files:
        r = backfill_one(path)
        if r is not None:
            results.append(r)

    n_json = len(json_files)
    n_ok = len(results)
    sum_matched = sum(x["matched"] for x in results)
    sum_total = sum(x["total"] for x in results)
    n_skip = n_json - n_ok
    skip_part = f", {n_skip} file bỏ qua/lỗi (xem log phía trên)" if n_skip else ""
    print(
        f"[SUMMARY] Backfill: {n_ok}/{n_json} file CSV đã xử lý, "
        f"tổng {sum_matched} dòng ghi đè Translation / {sum_total} dòng CSV{skip_part}"
    )

    # Sau khi backfill xong: gom toàn bộ CSV thành 1 file train text
    try:
        out_path = build_text_output_path()
        aggregate_csv_to_train_file(out_path)
    except Exception as e:
        print(f"[AGGREGATE ERROR] {e}")


if __name__ == "__main__":
    main()