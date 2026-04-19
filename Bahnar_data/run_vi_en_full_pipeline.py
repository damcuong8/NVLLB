#!/usr/bin/env python3
"""
Pipeline hoàn chỉnh: backfill → Vertex batch dịch Việt→Anh → merge vào CSV cuối.

Bước 1 (run_backfill_to_prompts):
  1a) Backfill vietnamese_translation từ align JSON → *.csv
  1b) Cắt audio segment, tạo train_<DATE_TAG>.csv
  1c) Sinh prompt TXT (Việt→Anh) + JSON stub rỗng theo video

Bước 2 (batch job, giống gemini_align_call.py về luồng GCS/job):
  - generationConfig: mặc định riêng trong file này (DEFAULT_GEN_* ở đầu script)
  - Input local: mặc định theo run_backfill_to_prompts.build_paths (prompts_<tag> / Translate_<tag>) hoặc --prompts-dirs / --json-stubs-dirs
  - Google Cloud Storage: prefix cấp 1 = date_tag đang chạy, ví dụ gs://bucket/<date-tag>/vi_en_batch/...
  - batch key = tên file; nếu nhiều cặp (--prompts-dirs) thì prefix tên folder/tên file
  - lấy toàn bộ prompt TXT trong các thư mục đã chỉ định
  - build requests.jsonl
  - upload GCS → submit Vertex batch job → poll → tải kết quả về local
  - parse predictions.jsonl và merge ngược vào JSON stub tương ứng

Bước 3 (merge_translations):
  Đọc JSON stubs → điền cột "Tiếng Anh" vào train_<DATE_TAG>.csv.

Ví dụ:
    python run_vi_en_full_pipeline.py --date-tag 08_04_2026
    python run_vi_en_full_pipeline.py --date-tag 08_04_2026 --skip-step1
    python run_vi_en_full_pipeline.py --date-tag 08_04_2026 --skip-step1 --skip-step2-api
    python run_vi_en_full_pipeline.py --date-tag 08_04_2026 --dry-run-api
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import gemini_align_call as _batch
import merge_translations as _merge
import run_backfill_to_prompts as _backfill

# ─── Config ──────────────────────────────────────────────────────────────────
DATE_TAGS: tuple[str, ...] = (
    "yt_vtv5_playlist_2000",
    "yt_vtv5_playlist_2000_2",
)

DEFAULT_MODEL = "gemini-3.1-flash-lite-preview"
DEFAULT_BUCKET = "translate_vie_eng_2"
DEFAULT_VERTEX_LOCATION = "global"
DEFAULT_POLL_INTERVAL_SECONDS = 600
DEFAULT_GCS_TRANSFER_TIMEOUT_S = 1800.0
DEFAULT_STEP2_WORK_DIR_NAME = ".vertex_batch_vi_en"
DEFAULT_WORK_DIR_GCS = "vi_en_runs_2"  # GCS prefix gốc: gs://bucket/<DEFAULT_WORK_DIR_GCS>/...
DEFAULT_GCS_INPUT_OBJECT = "Prompts_vi_en/requests.jsonl"
DEFAULT_GCS_OUTPUT_PREFIX = "Output_vi_en/"
DEFAULT_ERROR_PROMPTS_DIR_NAME = "vi_en_error_prompts"

RERUN_ERROR_SUFFIX = "_rerun_error"

# Generation (step 2 Vi→En)
DEFAULT_GEN_TEMPERATURE = 0.0
DEFAULT_GEN_MAX_OUTPUT_TOKENS = 65536
DEFAULT_GEN_THINKING_BUDGET: int | None = None
DEFAULT_GEN_THINKING_LEVEL: str | None = "LOW"


# ─── Step 2: Vertex batch job ────────────────────────────────────────────────

def resolve_prompt_stub_pairs(
    base_dir: Path,
    date_tag: str,
    prompts_dirs: list[str] | None,
    json_stubs_dirs: list[str] | None,
) -> list[tuple[Path, Path]]:
    """
    Mặc định: một cặp từ run_backfill_to_prompts.build_paths (prompts_<date_tag> / Translate_<date_tag>).
    Nếu truyền --prompts-dirs và --json-stubs-dirs: cùng số phần tử, từng cặp tương ứng.
    """
    if not prompts_dirs and not json_stubs_dirs:
        p = _backfill.build_paths(base_dir, date_tag)
        return [(p["prompts_dir"], p["json_stubs_dir"])]
    if not prompts_dirs or not json_stubs_dirs:
        raise SystemExit(
            "Cần cả --prompts-dirs và --json-stubs-dirs (cùng số phần tử), "
            "hoặc bỏ cả hai để dùng đường dẫn mặc định từ build_paths()."
        )
    if len(prompts_dirs) != len(json_stubs_dirs):
        raise SystemExit("--prompts-dirs và --json-stubs-dirs phải cùng số lượng.")
    pairs: list[tuple[Path, Path]] = []
    for a, b in zip(prompts_dirs, json_stubs_dirs):
        pairs.append((Path(a).expanduser().resolve(), Path(b).expanduser().resolve()))
    return pairs


def _join_gcs_path(prefix: str, child: str) -> str:
    base = prefix.strip("/")
    leaf = child.strip("/")
    if not base:
        return leaf
    if not leaf:
        return base
    return f"{base}/{leaf}"


def _load_json_dict(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items()}


def _extract_prompt_ids(prompt_text: str) -> list[str]:
    return re.findall(r"^(\d+):", prompt_text, re.MULTILINE)


def _build_generation_config(
    *,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    thinking_budget: int | None = None,
    thinking_level: str | None = None,
) -> dict[str, Any]:
    """generationConfig cho batch Vi→En; mặc định từ hằng DEFAULT_GEN_* trong file này."""
    temp = DEFAULT_GEN_TEMPERATURE if temperature is None else temperature
    mot = DEFAULT_GEN_MAX_OUTPUT_TOKENS if max_output_tokens is None else max_output_tokens
    tb = DEFAULT_GEN_THINKING_BUDGET if thinking_budget is None else thinking_budget
    tl = DEFAULT_GEN_THINKING_LEVEL if thinking_level is None else thinking_level

    cfg: dict[str, Any] = {
        "temperature": temp,
        "maxOutputTokens": mot,
        "responseMimeType": "application/json",
    }
    thinking: dict[str, Any] = {}
    if tb is not None:
        thinking["thinkingBudget"] = tb
    if tl:
        thinking["thinkingLevel"] = str(tl).strip()
    if thinking:
        cfg["thinkingConfig"] = thinking
    return cfg


def _batch_key_for_prompt(prompt_path: Path, *, prefix_parent: bool) -> str:
    if prefix_parent:
        return f"{prompt_path.parent.name}/{prompt_path.name}"
    return prompt_path.name


def _collect_pending_prompt_entries(
    prompt_stub_pairs: list[tuple[Path, Path]],
) -> tuple[list[tuple[Path, str]], dict[str, dict[str, Any]], int, int]:
    entries: list[tuple[Path, str]] = []
    pending: dict[str, dict[str, Any]] = {}
    skipped = 0
    prefix_parent = len(prompt_stub_pairs) > 1
    total_prompt_files = 0

    for prompts_dir, json_stubs_dir in prompt_stub_pairs:
        if not prompts_dir.is_dir():
            print(f"[WARN] Bỏ qua (không phải thư mục): {prompts_dir}")
            continue
        json_stubs_dir.mkdir(parents=True, exist_ok=True)
        prompt_files = sorted(prompts_dir.glob("*.txt"))
        total_prompt_files += len(prompt_files)
        for prompt_path in prompt_files:
            prompt_text = prompt_path.read_text(encoding="utf-8")
            ids_in_prompt = _extract_prompt_ids(prompt_text)
            if not ids_in_prompt:
                print(f"[WARN] Prompt không có ID hợp lệ: {prompt_path}")
                continue
            json_stem = prompt_path.stem
            json_path = json_stubs_dir / f"{json_stem}.json"
            existing = _load_json_dict(json_path)
            # Always enqueue every prompt file found in prompts_dir.
            # We still keep existing values safe during merge by not overwriting
            # non-empty keys in JSON stubs.
            missing_ids = ids_in_prompt
            key = _batch_key_for_prompt(prompt_path, prefix_parent=prefix_parent)
            if key in pending:
                raise ValueError(
                    f"Trùng batch key {key!r}. Đổi tên file hoặc tách folder; "
                    "hoặc chỉ dùng một cặp prompts/json-stubs."
                )
            entries.append((prompt_path, key))
            pending[key] = {
                "prompt_path": prompt_path,
                "json_path": json_path,
                "missing_ids": missing_ids,
                "all_ids": ids_in_prompt,
            }
    return entries, pending, skipped, total_prompt_files


def _normalize_translation_payload(payload: Any) -> dict[str, str] | None:
    """Accept either {id: text} or [{id, translation}] and normalize to dict."""
    if isinstance(payload, dict):
        return {str(k): str(v) for k, v in payload.items()}
    if isinstance(payload, list):
        out: dict[str, str] = {}
        for item in payload:
            if not isinstance(item, dict):
                continue
            seg_id = item.get("id")
            text = item.get("translation")
            if seg_id is None or text is None:
                continue
            key = str(seg_id).strip()
            val = str(text).strip()
            if key:
                out[key] = val
        return out
    return None


def _merge_batch_results_into_stubs(
    results_dir: Path,
    pending: dict[str, dict[str, Any]],
    *,
    newest_job_output_only: bool = True,
    dry_run: bool = False,
) -> dict[str, int]:
    stats = {
        "lines_read": 0,
        "jsonl_files": 0,
        "merged_files": 0,
        "written_keys": 0,
        "skipped_no_key": 0,
        "skipped_unknown_key": 0,
        "skipped_bad_json": 0,
        "failed_status": 0,
        "unparsed_model_json": 0,
        "error_prompt_files": 0,
    }
    touched_files: set[Path] = set()
    error_prompt_keys: set[str] = set()
    unknown_batch_keys: list[str] = []
    jsonl_files = _batch.iter_vertex_result_jsonl_files(
        results_dir,
        newest_job_output_only=newest_job_output_only,
    )
    stats["jsonl_files"] = len(jsonl_files)

    for jsonl_path in jsonl_files:
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                raw_line = line.strip()
                if not raw_line:
                    continue
                stats["lines_read"] += 1
                try:
                    obj = json.loads(raw_line)
                except json.JSONDecodeError:
                    stats["skipped_bad_json"] += 1
                    continue
                if not isinstance(obj, dict):
                    stats["skipped_bad_json"] += 1
                    continue

                parsed = _batch.parse_vertex_batch_output_line_obj(obj)
                if not parsed.key:
                    stats["skipped_no_key"] += 1
                    continue
                meta = pending.get(parsed.key)
                if meta is None:
                    stats["skipped_unknown_key"] += 1
                    unknown_batch_keys.append(str(parsed.key))
                    continue
                if parsed.status:
                    stats["failed_status"] += 1
                    error_prompt_keys.add(parsed.key)
                    print(f"[WARN] Batch status lỗi cho {parsed.key}: {parsed.status}")
                    continue
                parsed_data = _normalize_translation_payload(parsed.data)
                if not isinstance(parsed_data, dict):
                    stats["unparsed_model_json"] += 1
                    error_prompt_keys.add(parsed.key)
                    err = parsed.json_parse_error or "không parse được JSON object"
                    print(f"[WARN] Không parse được JSON cho {parsed.key}: {err}")
                    continue

                json_path = meta["json_path"]
                existing = _load_json_dict(json_path)
                missing_ids: list[str] = meta["missing_ids"]
                new_entries = 0
                for seg_id in missing_ids:
                    value = parsed_data.get(seg_id)
                    if value is None:
                        continue
                    value_str = str(value).strip()
                    if not value_str:
                        continue
                    existing[seg_id] = value_str
                    new_entries += 1
                if new_entries > 0:
                    if not dry_run:
                        ordered_existing: dict[str, str] = {}
                        for k in sorted(
                            existing.keys(),
                            key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x)),
                        ):
                            ordered_existing[k] = existing[k]
                        json_path.parent.mkdir(parents=True, exist_ok=True)
                        json_path.write_text(
                            json.dumps(ordered_existing, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                    touched_files.add(json_path)
                    stats["written_keys"] += new_entries

    if unknown_batch_keys:
        uniq = sorted(set(unknown_batch_keys))
        print(
            f"\n[INFO] skipped_unknown_key: {stats['skipped_unknown_key']} dòng trong jsonl, "
            f"{len(uniq)} key khác nhau — không có trong pending hiện tại:"
        )
        for k in uniq:
            print(f"  - {k!r}")

    incomplete_rows: list[tuple[Path, list[str], int]] = []
    for _pkey, meta in sorted(pending.items(), key=lambda kv: str(kv[1]["json_path"])):
        json_path: Path = meta["json_path"]
        all_ids: list[str] = meta["all_ids"]
        existing = _load_json_dict(json_path)
        missing_ids = [i for i in all_ids if not str(existing.get(i, "")).strip()]
        if missing_ids:
            incomplete_rows.append((json_path, missing_ids, len(all_ids)))
    if incomplete_rows:
        print(
            f"\n[INFO] JSON stub vẫn thiếu bản dịch (sau merge): {len(incomplete_rows)} file"
        )
        for jp, miss, n_all in incomplete_rows:
            miss_n = len(miss)
            if miss_n <= 20:
                ids_s = ", ".join(miss)
            else:
                ids_s = ", ".join(miss[:20]) + f", … (+{miss_n - 20} id)"
            print(f"  - {jp}  (thiếu {miss_n}/{n_all} id: {ids_s})")

    not_touched = [
        meta["json_path"]
        for meta in pending.values()
        if meta["json_path"] not in touched_files
    ]
    if not_touched:
        not_touched_sorted = sorted(set(not_touched), key=str)
        print(
            f"\n[INFO] JSON không được ghi trong lần merge này (0 cập nhật từ batch): "
            f"{len(not_touched_sorted)} file"
        )
        for jp in not_touched_sorted:
            print(f"  - {jp}")

    stats["merged_files"] = len(touched_files)
    if error_prompt_keys:
        out_dir = _SCRIPT_DIR / DEFAULT_ERROR_PROMPTS_DIR_NAME
        out_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        for key in sorted(error_prompt_keys):
            meta = pending.get(key)
            if not meta:
                continue
            prompt_path: Path = meta["prompt_path"]
            rel_key = key.replace("\\", "/")
            dest_path = out_dir / rel_key
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_text(prompt_path.read_text(encoding="utf-8"), encoding="utf-8")
            written += 1
        stats["error_prompt_files"] = written
    return stats


def run_step2_translate_batch(
    prompt_stub_pairs: list[tuple[Path, Path]],
    *,
    work_dir: Path,
    date_tag: str,
    credentials: str | None,
    project: str | None,
    location: str | None,
    bucket: str,
    input_object: str,
    manifest_object: str | None,
    output_prefix: str,
    model: str,
    poll_interval: int,
    transfer_timeout_s: float,
    job_display_name: str | None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    thinking_budget: int | None = None,
    thinking_level: str | None = None,
    dry_run: bool = False,
) -> None:
    print("\n=== STEP 2: Vertex batch dịch Việt → Anh ===")
    if not prompt_stub_pairs:
        raise ValueError("Cần ít nhất một cặp (prompts_dir, json_stubs_dir).")

    entries, pending, skipped, total = _collect_pending_prompt_entries(prompt_stub_pairs)
    if total == 0:
        print("[WARN] Không có file prompt *.txt trong các thư mục đã chỉ định.")
        return

    print(f"Prompt tổng: {total} | chờ dịch: {len(entries)} | đã đủ: {skipped}")
    if not entries:
        print("[STEP 2] Không còn prompt nào cần dịch.")
        return

    if dry_run:
        print("[DRY-RUN] Không submit batch job.")
        return

    work_dir = work_dir.expanduser().resolve() / date_tag
    work_dir.mkdir(parents=True, exist_ok=True)
    generation_config = _build_generation_config(
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        thinking_budget=thinking_budget,
        thinking_level=thinking_level,
    )
    jsonl_path, manifest_path, folder_map_path = _batch.write_jsonl_and_manifest(
        entries,
        work_dir,
        generation_config=generation_config,
        system_instruction=None,
        safety_settings=None,
        labels=None,
    )
    print(f"Wrote {jsonl_path}")
    print(f"Wrote {manifest_path}")
    print(f"Wrote {folder_map_path}")
    print(f"Wrote {work_dir / 'generation_params.json'}")

    cred_path = credentials or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if not cred_path:
        raise SystemExit(
            "Step 2 batch cần --credentials hoặc biến môi trường GOOGLE_APPLICATION_CREDENTIALS."
        )
    _batch.apply_credentials(cred_path)
    cred_path = os.environ["GOOGLE_APPLICATION_CREDENTIALS"]

    resolved_project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not resolved_project and cred_path:
        resolved_project = _batch.load_service_account_project(cred_path)
    if resolved_project:
        os.environ["GOOGLE_CLOUD_PROJECT"] = resolved_project
    os.environ["GOOGLE_CLOUD_LOCATION"] = location or os.environ.get(
        "GOOGLE_CLOUD_LOCATION", DEFAULT_VERTEX_LOCATION
    )

    gcs_prefix = str(DEFAULT_WORK_DIR_GCS or "").strip("/")
    if gcs_prefix:
        print(f"GCS prefix: {gcs_prefix}/")
        input_object = _join_gcs_path(gcs_prefix, input_object)
    else:
        print("GCS prefix: (none)")
    if manifest_object is None:
        parent = Path(input_object).parent
        manifest_object = (
            "manifest.json"
            if str(parent) in (".", "")
            else str(parent / "manifest.json").replace("\\", "/")
        )
    else:
        if gcs_prefix:
            manifest_object = _join_gcs_path(gcs_prefix, manifest_object)
    if gcs_prefix:
        output_prefix = _join_gcs_path(gcs_prefix, output_prefix)

    src_uri = f"gs://{bucket}/{input_object}"
    dest_prefix = f"gs://{bucket}/{output_prefix}"
    mp = Path(manifest_object)
    gen_meta_object = (
        "generation_params.json"
        if str(mp.parent) in (".", "")
        else str(mp.parent / "generation_params.json").replace("\\", "/")
    )
    uploads = [
        (str(work_dir / "requests.jsonl"), input_object),
        (str(work_dir / "manifest.json"), manifest_object),
        (str(work_dir / "generation_params.json"), gen_meta_object),
    ]
    _batch.gcs_upload_files(
        cred_path,
        bucket,
        uploads,
        resolved_project,
        transfer_timeout_s=transfer_timeout_s,
    )

    job_name = _batch.submit_batch_job(
        model=model,
        src_gcs_uri=src_uri,
        dest_gcs_prefix=dest_prefix,
        display_name=job_display_name,
    )
    latest_p, hist_p = _batch.save_vertex_batch_job_ref(
        work_dir,
        job_name,
        model=model,
        src_uri=src_uri,
        dest_prefix=dest_prefix,
    )
    print(f"Job mới nhất → {latest_p}")
    print(f"Lịch sử job → {hist_p}")

    _batch.poll_batch_job(job_name, poll_interval)

    _batch.gcs_download_prefix(
        cred_path,
        bucket,
        output_prefix.strip("/"),
        work_dir / "results",
        resolved_project,
        transfer_timeout_s=transfer_timeout_s,
    )
    print(f"Kết quả batch đã tải về: {work_dir / 'results'}")

    stats = _merge_batch_results_into_stubs(
        work_dir / "results",
        pending,
        newest_job_output_only=True,
        dry_run=False,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def run_step2_map_local_results(
    prompt_stub_pairs: list[tuple[Path, Path]],
    *,
    results_dir: Path,
    dry_run: bool = False,
) -> None:
    print("\n=== STEP 2: Map kết quả local vào JSON stubs ===")
    if not prompt_stub_pairs:
        raise ValueError("Cần ít nhất một cặp (prompts_dir, json_stubs_dir).")
    if not results_dir.is_dir():
        raise FileNotFoundError(f"results_dir không tồn tại: {results_dir}")

    entries, pending, skipped, total = _collect_pending_prompt_entries(prompt_stub_pairs)
    if total == 0:
        print("[WARN] Không có file prompt *.txt trong các thư mục đã chỉ định.")
        return
    print(f"Prompt tổng: {total} | chờ dịch: {len(entries)} | đã đủ: {skipped}")
    if not entries:
        print("[STEP 2] Không còn prompt nào cần map vào JSON.")
        return

    stats = _merge_batch_results_into_stubs(
        results_dir,
        pending,
        newest_job_output_only=True,
        dry_run=dry_run,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


# ─── Step 3: merge_translations ──────────────────────────────────────────────

def _load_translations_merged(translate_dirs: list[Path]) -> dict[str, dict[str, str]]:
    """Gộp *.json từ nhiều thư mục (stem trùng → giữ bản gặp trước)."""
    merged: dict[str, dict[str, str]] = {}
    for d in translate_dirs:
        if not d.is_dir():
            print(f"[WARN] Bỏ qua (không phải thư mục): {d}")
            continue
        part = _merge.load_translations(d)
        for stem, data in part.items():
            if stem in merged:
                print(f"[WARN] Trùng {stem}.json ở nhiều thư mục; giữ bản đã load trước.")
                continue
            merged[stem] = data
    return merged


def run_step3_merge(input_csv: Path, translate_dirs: list[Path]) -> None:
    print("\n=== STEP 3: Merge Tiếng Anh vào CSV ===")
    if not input_csv.exists():
        raise FileNotFoundError(f"CSV không tồn tại: {input_csv}")
    if not translate_dirs:
        raise ValueError("Cần ít nhất một thư mục chứa JSON dịch.")
    for d in translate_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"Translation dir không tồn tại: {d}")

    translations = _load_translations_merged(translate_dirs)
    print(f"  Loaded {len(translations)} JSON files (từ {len(translate_dirs)} thư mục).")

    translations_by_canonical: dict[str, dict[str, str]] = {}
    for name, data in translations.items():
        key = _merge.canonical_video_name(name)
        if key not in translations_by_canonical:
            translations_by_canonical[key] = data

    for d in translate_dirs:
        if d.is_dir():
            t_one = _merge.load_translations(d)
            _merge.check_json_duplicates(t_one)

    with open(input_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    en_col = _merge.EN_COL
    if _merge.AUDIO_PATH_COL not in fieldnames:
        print(f"[ERROR] Cột '{_merge.AUDIO_PATH_COL}' không tồn tại trong CSV.")
        return
    if en_col not in fieldnames:
        fieldnames.append(en_col)

    count_mismatch_rows = _merge.check_csv_json_count_mismatch(
        rows, translations, translations_by_canonical
    )

    filled = 0
    missing_json_by_video: dict[str, _merge.MergeIssueGroup] = {}
    unparseable_paths: dict[str, _merge.MergeIssueGroup] = {}
    missing_key_by_video: dict[str, _merge.MergeIssueGroup] = {}

    for row in rows:
        audio_path = row[_merge.AUDIO_PATH_COL]
        video_name, seg_id = _merge.parse_audio_stem(audio_path)
        if video_name is None:
            _merge.merge_issue_track(unparseable_paths, audio_path, audio_path)
            continue

        video_trans = translations.get(video_name) or translations_by_canonical.get(
            _merge.canonical_video_name(video_name)
        )
        if video_trans is None:
            _merge.merge_issue_track(
                missing_json_by_video,
                video_name,
                Path(audio_path).name,
            )
            continue

        translation = video_trans.get(seg_id, "")
        if translation:
            row[en_col] = translation
            filled += 1
        else:
            _merge.merge_issue_track(
                missing_key_by_video,
                video_name,
                f"seg {seg_id} ← {Path(audio_path).name}",
            )

    input_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(input_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n_missing_json = _merge.merge_issue_total(missing_json_by_video) + _merge.merge_issue_total(
        unparseable_paths
    )
    n_missing_key = _merge.merge_issue_total(missing_key_by_video)

    total = len(rows)
    print(f"\nResults ({total} rows):")
    print(f"  Filled          : {filled}")
    print(f"  Missing JSON    : {n_missing_json}")
    print(f"  Missing key     : {n_missing_key}")
    print(f"  Count mismatch  : {len(count_mismatch_rows)}")

    if missing_json_by_video or unparseable_paths:
        print("\n[Missing JSON]")
        miss_lines = [
            *_merge.format_unparseable_report(unparseable_paths),
            *_merge.format_missing_json_report(missing_json_by_video),
        ]
        print("\n".join(miss_lines))
    if missing_key_by_video:
        print("\n[Missing key in JSON]")
        print("\n".join(_merge.format_missing_key_report(missing_key_by_video)))
    if count_mismatch_rows:
        print("\n[CSV rows != JSON keys]")
        print("\n".join(count_mismatch_rows))

    print(f"\nOutput: {input_csv}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pipeline Vi→En: backfill → Vertex batch → merge CSV.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python run_vi_en_full_pipeline.py --date-tag 08_04_2026
  python run_vi_en_full_pipeline.py --date-tag 08_04_2026 --skip-step1
  python run_vi_en_full_pipeline.py --date-tag 08_04_2026 --dry-run-api
  python run_vi_en_full_pipeline.py --date-tag 08_04_2026 --skip-step1 --skip-step2-api
""",
    )
    p.add_argument(
        "--date-tag",
        default=DATE_TAGS[0] if DATE_TAGS else None,
        help=(
            "Chạy 1 DATE_TAG (mặc định: phần tử đầu của DATE_TAGS). "
            "Dùng trong build_paths() (align/csv/audio/prompts theo tag). "
            "Prefix GCS lấy từ DEFAULT_WORK_DIR_GCS (không gắn date-tag)."
        ),
    )
    p.add_argument(
        "--date-tags",
        nargs="*",
        default=None,
        metavar="TAG",
        help="Chạy nhiều DATE_TAG (override --date-tag). Mặc định: DATE_TAGS trong file.",
    )
    p.add_argument(
        "--date-tags-file",
        type=str,
        default=None,
        metavar="PATH",
        help="File UTF-8, mỗi dòng 1 DATE_TAG (bỏ dòng trống và dòng bắt đầu bằng #).",
    )
    p.add_argument(
        "--base-dir",
        type=Path,
        default=_SCRIPT_DIR,
        help="Thư mục gốc Bahnar_data (mặc định: cùng thư mục script).",
    )
    p.add_argument(
        "--prompts-dirs",
        nargs="*",
        default=None,
        metavar="DIR",
        help=(
            "Một hoặc nhiều thư mục chứa prompt *.txt (Vi→En). "
            "Phải dùng cùng --json-stubs-dirs (cùng số phần tử). "
            "Mặc định: build_paths() → viet_to_en_prompts/prompts_<tag>/."
        ),
    )
    p.add_argument(
        "--json-stubs-dirs",
        nargs="*",
        default=None,
        metavar="DIR",
        help=(
            "Thư mục JSON stub tương ứng từng phần trong --prompts-dirs. "
            "Mặc định: build_paths() → viet_to_en_jsons/Translate_<tag>/."
        ),
    )

    api = p.add_argument_group("Vertex batch (step 2)")
    api.add_argument("--credentials", type=str, default=None, help="Service Account JSON key path.")
    api.add_argument("--project", type=str, default=None, help="GCP project ID.")
    api.add_argument(
        "--location",
        type=str,
        default=os.environ.get("GOOGLE_CLOUD_LOCATION", DEFAULT_VERTEX_LOCATION),
        help=f"Vertex AI location (mặc định: env GOOGLE_CLOUD_LOCATION hoặc {DEFAULT_VERTEX_LOCATION}).",
    )
    api.add_argument("--bucket", type=str, default=DEFAULT_BUCKET, help="GCS bucket name.")
    api.add_argument(
        "--batch-work-dir",
        type=Path,
        default=_SCRIPT_DIR / DEFAULT_STEP2_WORK_DIR_NAME,
        help="Thư mục local chứa requests.jsonl/results của step 2.",
    )
    api.add_argument(
        "--input-object",
        type=str,
        default=DEFAULT_GCS_INPUT_OBJECT,
        help="Object path trên GCS cho requests.jsonl (sẽ được prepend DEFAULT_WORK_DIR_GCS nếu có).",
    )
    api.add_argument(
        "--manifest-object",
        type=str,
        default=None,
        help="Object path trên GCS cho manifest.json (mặc định cùng folder với input-object).",
    )
    api.add_argument(
        "--output-prefix",
        type=str,
        default=DEFAULT_GCS_OUTPUT_PREFIX,
        help="Prefix output GCS cho batch job (sẽ được prepend DEFAULT_WORK_DIR_GCS nếu có).",
    )
    api.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"Gemini model ID (mặc định: {DEFAULT_MODEL}).")
    api.add_argument(
        "--poll-interval",
        type=int,
        default=DEFAULT_POLL_INTERVAL_SECONDS,
        help="Giãn cách giữa mỗi lần hỏi trạng thái batch job.",
    )
    api.add_argument(
        "--gcs-transfer-timeout",
        type=float,
        default=DEFAULT_GCS_TRANSFER_TIMEOUT_S,
        help="Timeout (giây) cho upload/download GCS.",
    )
    api.add_argument(
        "--job-display-name",
        type=str,
        default=None,
        help="Optional display name cho Vertex batch job.",
    )
    api.add_argument(
        "--map-local-results-dir",
        type=Path,
        default=None,
        help=(
            "Thư mục local chứa kết quả batch đã tải về (thường là .../results). "
            "Nếu dùng cờ này, step 2 sẽ KHÔNG gọi Vertex API, chỉ map predictions vào JSON stubs."
        ),
    )

    gen = p.add_argument_group(
        "generation (step 2, mặc định = DEFAULT_GEN_* trong run_vi_en_full_pipeline.py)",
    )
    gen.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=f"Mặc định: {DEFAULT_GEN_TEMPERATURE} (hằng DEFAULT_GEN_TEMPERATURE trong file này).",
    )
    gen.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help=f"Mặc định: {DEFAULT_GEN_MAX_OUTPUT_TOKENS} (hằng DEFAULT_GEN_MAX_OUTPUT_TOKENS trong file này).",
    )
    gen.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help=(
            "generationConfig.thinkingConfig.thinkingBudget. "
            f"Mặc định: {DEFAULT_GEN_THINKING_BUDGET} (None = bỏ field)."
        ),
    )
    gen.add_argument(
        "--thinking-level",
        type=str,
        default=None,
        help=(
            "generationConfig.thinkingConfig.thinkingLevel. "
            f"Mặc định: {DEFAULT_GEN_THINKING_LEVEL!r}."
        ),
    )

    skip = p.add_argument_group("Bỏ qua bước")
    skip.add_argument("--skip-step1", action="store_true", help="Bỏ qua step 1 (backfill + audio + prompts).")
    skip.add_argument("--skip-step1-backfill", action="store_true", help="Step 1: bỏ step 1a (backfill).")
    skip.add_argument("--skip-step1-audio", action="store_true", help="Step 1: bỏ step 1b (cắt audio + CSV).")
    skip.add_argument("--skip-step1-prompts", action="store_true", help="Step 1: bỏ step 1c (sinh prompt).")
    skip.add_argument("--skip-step2-api", action="store_true", help="Bỏ qua step 2 (Vertex batch).")
    skip.add_argument("--skip-step3", action="store_true", help="Bỏ qua step 3 (merge CSV).")
    skip.add_argument("--dry-run-api", action="store_true", help="Step 2: chỉ in danh sách prompt, không submit batch.")
    skip.add_argument(
        "--rerun-error",
        action="store_true",
        help=(
            "Chạy lại các prompt lỗi từ vi_en_error_prompts/. "
            "Tự động skip step1, thêm hậu tố '_rerun_error' vào batch-work-dir/input-object/output-prefix, "
            "và bỏ prepend GCS prefix để không ghi đè run gốc."
        ),
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = args.base_dir.resolve()

    if args.rerun_error:
        args.skip_step1 = True
        args.batch_work_dir = Path(str(args.batch_work_dir) + RERUN_ERROR_SUFFIX)
        if RERUN_ERROR_SUFFIX not in args.input_object:
            args.input_object = args.input_object.replace(
                "Prompts_vi_en/", f"Prompts_vi_en{RERUN_ERROR_SUFFIX}/"
            )
        if RERUN_ERROR_SUFFIX not in args.output_prefix:
            args.output_prefix = args.output_prefix.rstrip("/") + f"{RERUN_ERROR_SUFFIX}/"

    tags: list[str] = []
    if args.date_tags_file:
        p = Path(args.date_tags_file).expanduser().resolve()
        if not p.is_file():
            raise SystemExit(f"--date-tags-file không tồn tại: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            tags.append(s)
    if args.date_tags is not None:
        tags.extend([t.strip() for t in args.date_tags if t.strip()])
    if not tags:
        tags = [t for t in DATE_TAGS if str(t).strip()]
    if not tags:
        tags = [str(args.date_tag).strip()]

    # Pre-compute paths and prompt/stub pairs for every tag.
    error_prompts_base = base_dir / DEFAULT_ERROR_PROMPTS_DIR_NAME
    tag_infos: list[dict[str, Any]] = []
    for date_tag in tags:
        if not date_tag:
            continue
        paths = _backfill.build_paths(base_dir, date_tag)
        if args.rerun_error:
            error_prompt_dir = error_prompts_base / f"prompts_{date_tag}"
            prompt_stub_pairs = [(error_prompt_dir, paths["json_stubs_dir"])]
        else:
            prompt_stub_pairs = resolve_prompt_stub_pairs(
                base_dir,
                date_tag,
                args.prompts_dirs,
                args.json_stubs_dirs,
            )
        tag_infos.append({
            "date_tag": date_tag,
            "paths": paths,
            "prompt_stub_pairs": prompt_stub_pairs,
        })

    if not tag_infos:
        raise SystemExit("Không có date_tag hợp lệ để chạy.")

    print("=" * 60)
    print(f"Pipeline Vi→En  |  {len(tag_infos)} tag(s): "
          + ", ".join(t["date_tag"] for t in tag_infos))
    print(f"  base_dir : {base_dir}")
    for info in tag_infos:
        dt = info["date_tag"]
        for i, (pd, jd) in enumerate(info["prompt_stub_pairs"], 1):
            print(f"  [{dt}] prompts[{i}] : {pd}")
            print(f"  [{dt}] stubs[{i}]   : {jd}")
        print(f"  [{dt}] train CSV   : {info['paths']['output_csv']}")
    print("=" * 60)

    # ── Step 1: chạy backfill + audio + sinh prompt cho TẤT CẢ tags ──────
    if not args.skip_step1:
        print("\n" + "=" * 60)
        print("=== STEP 1: Backfill + audio + sinh prompt (tất cả tags) ===")
        print("=" * 60)
        for idx, info in enumerate(tag_infos, 1):
            dt = info["date_tag"]
            paths = info["paths"]
            print(f"\n--- Step 1 [{dt}] ({idx}/{len(tag_infos)}) ---")

            if not args.skip_step1_backfill:
                _backfill.run_step1_backfill(paths["json_dir"], paths["csv_dir"])
            else:
                print("[SKIP] Step 1a (backfill)")

            if not args.skip_step1_audio:
                _backfill.run_step2_build_dataset(
                    paths["csv_dir"],
                    paths["audio_root"],
                    paths["output_segments_dir"],
                    paths["output_csv"],
                )
            else:
                print("[SKIP] Step 1b (cắt audio + CSV)")

            if not args.skip_step1_prompts:
                if args.prompts_dirs is not None:
                    print(
                        "[WARN] Step 1c luôn ghi prompt/stub vào thư mục mặc định theo date_tag. "
                        "Nếu bạn cần file ở --prompts-dirs khác, hãy tự copy hoặc sinh prompt riêng."
                    )
                _backfill.run_step3_generate_prompts(
                    paths["output_csv"],
                    paths["prompts_dir"],
                    paths["json_stubs_dir"],
                )
            else:
                print("[SKIP] Step 1c (sinh prompt)")
    else:
        print("\n[SKIP] Step 1 (toàn bộ)")

    # ── Step 2: gộp prompt từ TẤT CẢ tags → 1 batch API call ─────────────
    if not args.skip_step2_api:
        print("\n" + "=" * 60)
        if args.map_local_results_dir is not None:
            print("=== STEP 2: Map local results vào JSON (gộp tất cả tags) ===")
        else:
            print("=== STEP 2: Vertex batch dịch Việt → Anh (gộp tất cả tags) ===")
        print("=" * 60)

        all_prompt_stub_pairs: list[tuple[Path, Path]] = []
        for info in tag_infos:
            all_prompt_stub_pairs.extend(info["prompt_stub_pairs"])

        if args.map_local_results_dir is not None:
            run_step2_map_local_results(
                all_prompt_stub_pairs,
                results_dir=args.map_local_results_dir.expanduser().resolve(),
                dry_run=args.dry_run_api,
            )
        else:
            combined_tag = "__".join(t["date_tag"] for t in tag_infos)
            run_step2_translate_batch(
                all_prompt_stub_pairs,
                work_dir=args.batch_work_dir,
                date_tag=combined_tag,
                credentials=args.credentials,
                project=args.project,
                location=args.location,
                bucket=args.bucket,
                input_object=args.input_object,
                manifest_object=args.manifest_object,
                output_prefix=args.output_prefix,
                model=args.model,
                poll_interval=args.poll_interval,
                transfer_timeout_s=args.gcs_transfer_timeout,
                job_display_name=args.job_display_name,
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
                thinking_budget=args.thinking_budget,
                thinking_level=args.thinking_level,
                dry_run=args.dry_run_api,
            )
    else:
        print("\n[SKIP] Step 2 (Vertex batch)")

    # ── Step 3: merge CSV cho từng tag ────────────────────────────────────
    if not args.skip_step3:
        print("\n" + "=" * 60)
        print("=== STEP 3: Merge Tiếng Anh vào CSV (tất cả tags) ===")
        print("=" * 60)
        for idx, info in enumerate(tag_infos, 1):
            dt = info["date_tag"]
            paths = info["paths"]
            translate_dirs = [p[1] for p in info["prompt_stub_pairs"]]
            print(f"\n--- Step 3 [{dt}] ({idx}/{len(tag_infos)}) ---")
            run_step3_merge(paths["output_csv"], translate_dirs)
    else:
        print("\n[SKIP] Step 3")

    print("\n" + "=" * 60)
    print("Pipeline hoàn tất.")
    print("=" * 60)


if __name__ == "__main__":
    main()
