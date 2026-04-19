#!/usr/bin/env python3
"""
Vertex AI batch: gom file .txt trong nhiều folder → JSONL trên GCS, submit batch job.

Chạy trong conda env s2t (khuyến nghị):
  conda activate s2t
  python gemini_align_call.py --help

Cần: pip install google-genai google-cloud-storage (đã cài trong env s2t).
Khuyến nghị: pip install json-repair — khi model trả JSON hợp lệ gần đúng (vd. dấu \" thừa
trong chuỗi tiếng Việt), bước parse batch sẽ tự sửa thay vì ghi _unparsed_model_text.

Biến môi trường thường dùng:
conda activate s2t
export GOOGLE_CLOUD_PROJECT=your-project
export GOOGLE_CLOUD_LOCATION=global
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json

Quyền: Service Account cần đọc/ghi object trên bucket; Vertex AI Service Agent của project
cần quyền đọc input và ghi output batch (xem doc Vertex batch từ GCS).

Tham số generate (generationConfig, systemInstruction, safetySettings) bám
https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/inference
(JSON camelCase trong từng request batch).

Ba chế độ (bắt buộc một trong ba):
  --local-json   Chỉ tạo JSONL + manifest + generation_params dưới --work-dir.
  --full         Build → upload GCS → submit batch → poll → tải kết quả về work-dir/results/.
                 Có thể thêm --map-after-full để ngay sau đó ghi align *.json (như --map-results).
  --map-results  Chỉ bước map: parse *.jsonl → ghi .json (không gộp được với --full trên cùng dòng).

Giá trị mặc định bucket/folders/model/...: các hằng DEFAULT_* và get_default_batch_config().
"""

from __future__ import annotations

import argparse
import json
import random
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    from json_repair import repair_json as _json_repair_json  # type: ignore[import-untyped]
except ImportError:
    _json_repair_json = None

DEFAULT_BUCKET = "align_bdq_data"
# Upload/download GCS: mặc định retry deadline ~120s dễ fail với requests.jsonl lớn / mạng chậm.
DEFAULT_GCS_TRANSFER_TIMEOUT_S = 1800.0
_SCRIPT_DIR = Path(__file__).resolve().parent

# -----------------------------------------------------------------------------
# THAM SỐ MẶC ĐỊNH — chỉnh tại đây (argparse + get_default_batch_config dùng chung)
# -----------------------------------------------------------------------------

DEFAULT_MODEL = "gemini-3.1-flash-lite-preview"
DEFAULT_VERTEX_LOCATION = "global"
DEFAULT_GCS_INPUT_OBJECT = "Prompts/requests.jsonl"
DEFAULT_GCS_OUTPUT_PREFIX = "Output/"
DEFAULT_WORK_DIR_NAME = ".vertex_batch_work"
DEFAULT_POLL_INTERVAL_SECONDS = 900
DEFAULT_WORK_DIR_GCS = "align_runs_yt_vtv5_playlist_3"
DEFAULT_VERTEX_API_MAX_RETRIES = 8
DEFAULT_VERTEX_API_RETRY_BASE_SECONDS = 60.0
DEFAULT_VERTEX_API_RETRY_MAX_SECONDS = 300.0
TYPE_PROMPT = "Master"
# Thư mục chứa align_*/ với file .json đã tạo sẵn (generate_prompts_first_align.py)
DEFAULT_ALIGN_JSON_ROOT = _SCRIPT_DIR / "Align_result_json" / f"{TYPE_PROMPT}_results"

# Tuple: nhiều folder → gom hết *.txt vào MỘT requests.jsonl / MỘT job batch Vertex.
# Batch key = tên file .txt; bắt buộc không trùng key giữa các folder (hoặc dùng --key-prefix-parent).
# Kết quả batch: mỗi dòng JSONL có cùng key → --map-results ghi đúng file {stem}.json theo key.
# Nhiều folder prompt: khi build batch, ghi work-dir/key_align_folder_map.json
#   { "tên_folder": ["batch_key", ...], ... }; --map-results đọc file đó để ghi đúng align_{tên}/.
# Một folder align duy nhất: phải có file map → align_{tên_folder_prompt}/.
DEFAULT_PROMPT_FOLDERS: tuple[str, ...] = (
    str(_SCRIPT_DIR / f"Prompts_{TYPE_PROMPT}/yt_vtv5_playlist_2000_2"),
    str(_SCRIPT_DIR / f"Prompts_{TYPE_PROMPT}/yt_vtv5_playlist_2000"),
)

DEFAULT_GEN_TEMPERATURE = 0.0
DEFAULT_GEN_MAX_OUTPUT_TOKENS = 65536
DEFAULT_GEN_THINKING_BUDGET: int | None = None
DEFAULT_GEN_THINKING_LEVEL: str | None = "MEDIUM"

# None = dùng env GOOGLE_APPLICATION_CREDENTIALS hoặc truyền --credentials
DEFAULT_CREDENTIALS_PATH: str | None = None
# None = dùng env GOOGLE_CLOUD_PROJECT hoặc project_id trong file SA
DEFAULT_PROJECT_ID: str | None = None

# work-dir: job vừa submit (ghi đè mỗi lần submit trong chế độ --full)
DEFAULT_VERTEX_LATEST_JOB_FILE = "vertex_batch_latest_job.txt"
# work-dir: append mỗi lần submit — giữ lịch sử, không mất job cũ
DEFAULT_VERTEX_JOB_HISTORY_JSONL = "vertex_batch_job_history.jsonl"
# Cùng work-dir với manifest: { tên_thư_mục_prompt: [batch_key, ...] } → align_{tên_thư_mục_prompt}/
KEY_ALIGN_FOLDER_MAP_FILENAME = "key_align_folder_map.json"


def get_default_batch_config() -> dict:
    """
    Snapshot dict cho import / debug; nguồn sự thật là các hằng DEFAULT_* phía trên.

    generation.thinking_budget / thinking_level:
        → thinkingConfig. None = bỏ field (model tự động), trừ thinking_level có thể set chuỗi.
    """
    return {
        "bucket": DEFAULT_BUCKET,
        "model": DEFAULT_MODEL,
        "location": DEFAULT_VERTEX_LOCATION,
        "input_object": DEFAULT_GCS_INPUT_OBJECT,
        "output_prefix": DEFAULT_GCS_OUTPUT_PREFIX,
        "work_dir_name": DEFAULT_WORK_DIR_NAME,
        "poll_interval_seconds": DEFAULT_POLL_INTERVAL_SECONDS,
        "folders": DEFAULT_PROMPT_FOLDERS,
        "generation": {
            "temperature": DEFAULT_GEN_TEMPERATURE,
            "max_output_tokens": DEFAULT_GEN_MAX_OUTPUT_TOKENS,
            "thinking_budget": DEFAULT_GEN_THINKING_BUDGET,
            "thinking_level": DEFAULT_GEN_THINKING_LEVEL,
        },
        "vertex_latest_job_file": DEFAULT_VERTEX_LATEST_JOB_FILE,
        "vertex_job_history_jsonl": DEFAULT_VERTEX_JOB_HISTORY_JSONL,
    }


def align_translate_results_dir(
    date_tag: str,
    *,
    align_json_root: Path | None = None,
) -> Path:
    """Thư mục đích: .../Align_result_json/Translate_results/align_{date_tag}/"""
    root = Path(align_json_root).expanduser().resolve() if align_json_root else DEFAULT_ALIGN_JSON_ROOT
    return (root / f"align_{date_tag}").resolve()


def load_batch_key_to_folder_tag(map_path: Path) -> dict[str, str]:
    """
    Đọc key_align_folder_map.json → tra cứu batch key → tên folder prompt (vd. yt_vtv5_playlist_200).

    File JSON: object { "folder_name": ["key1", "key2", ...], ... } (key trùng giữa hai folder → lỗi).
    """
    with open(map_path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(
            f"{map_path.name} phải là JSON object: {{\"tên_folder\": [\"key\", ...], ...}}"
        )
    rev: dict[str, str] = {}
    for folder_tag, keys in data.items():
        if not isinstance(keys, list):
            raise ValueError(
                f"{map_path.name}: giá trị cho {folder_tag!r} phải là mảng các batch key (string)."
            )
        ft = str(folder_tag)
        for k in keys:
            if not isinstance(k, str):
                continue
            if k in rev:
                raise ValueError(
                    f"{map_path.name}: batch key trùng {k!r} (folder {rev[k]!r} và {ft!r})."
                )
            rev[k] = ft
    return rev


def align_json_stem_from_batch_key(batch_key: str) -> str:
    """
    Batch key (thường là tên file prompt .txt) -> stem file JSON trong align_*.

    Khớp generate_prompts_first_align: CSV stem `X` -> `prompt_X.txt` -> file `X.json`.
    Nếu tên prompt có hậu tố mô tả `_TIẾNG_...`, chỉ lấy phần stem video phía trước.
    """
    name = Path(batch_key).name
    base = name[:-4] if name.lower().endswith(".txt") else name
    if base.startswith("prompt_"):
        base = base[len("prompt_") :]
    sep = "_TIẾNG_"
    if sep in base:
        base = base.split(sep, 1)[0]
    if not base:
        raise ValueError(f"Empty JSON stem derived from batch key {batch_key!r}")
    return base


def load_service_account_project(credentials_path: str) -> str | None:
    with open(credentials_path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("project_id")


def collect_txt_entries(
    folders: list[str],
    key_prefix_parent: bool,
) -> list[tuple[Path, str]]:
    """
    Gom tuần tự mọi `folders`: mỗi folder lấy `*.txt`, append vào một list chung.

    Một batch = một danh sách này → một JSONL. `batch_key` mặc định là basename file;
    trùng tên giữa hai folder sẽ bị `check_duplicate_keys` chặn trừ khi bật
    `key_prefix_parent` (key thành ``{tên_folder}/{basename}``).
    """
    entries: list[tuple[Path, str]] = []
    for folder in folders:
        root = Path(folder).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Not a directory: {root}")
        parent_name = root.name
        for p in sorted(root.glob("*.txt")):
            if not p.is_file():
                continue
            base = p.name
            key = base
            if key_prefix_parent:
                key = f"{parent_name}/{key}"
            entries.append((p.resolve(), key))
    return entries


def check_duplicate_keys(entries: list[tuple[Path, str]]) -> None:
    seen: dict[str, Path] = {}
    for path, key in entries:
        if key in seen:
            raise ValueError(
                f"Duplicate batch key {key!r}: {seen[key]} and {path}. "
                "Use --key-prefix-parent or remove duplicates."
            )
        seen[key] = path


def _deep_merge_dict(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def build_generation_config(args: argparse.Namespace) -> dict:
    """
    Build generationConfig (camelCase) from CLI; omit unset optional fields.
    """
    cfg: dict = {
        "temperature": args.temperature,
        "maxOutputTokens": args.max_output_tokens,
    }
    if args.top_p is not None:
        cfg["topP"] = args.top_p
    if args.top_k is not None:
        cfg["topK"] = args.top_k
    if args.candidate_count is not None:
        cfg["candidateCount"] = args.candidate_count
    if args.presence_penalty is not None:
        cfg["presencePenalty"] = args.presence_penalty
    if args.frequency_penalty is not None:
        cfg["frequencyPenalty"] = args.frequency_penalty
    if args.stop_sequences:
        cfg["stopSequences"] = list(args.stop_sequences)
    if args.response_mime_type:
        cfg["responseMimeType"] = args.response_mime_type.strip()
    if args.response_schema is not None:
        cfg["responseSchema"] = args.response_schema
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.response_logprobs:
        cfg["responseLogprobs"] = True
    if args.logprobs is not None:
        cfg["logprobs"] = args.logprobs
    if args.audio_timestamp:
        cfg["audioTimestamp"] = True
    if args.media_resolution:
        cfg["mediaResolution"] = args.media_resolution.strip()
    if args.response_modalities:
        cfg["responseModalities"] = list(args.response_modalities)
    thinking: dict = {}
    if args.thinking_budget is not None:
        thinking["thinkingBudget"] = args.thinking_budget
    if args.thinking_level:
        thinking["thinkingLevel"] = args.thinking_level.strip()
    if thinking:
        cfg["thinkingConfig"] = thinking

    if args.generation_config_json is not None:
        cfg = _deep_merge_dict(cfg, args.generation_config_json)

    return cfg


def load_json_file(path: str) -> dict | list:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_request_line(
    text: str,
    *,
    generation_config: dict,
    system_instruction: dict | None = None,
    safety_settings: list | None = None,
    labels: dict[str, str] | None = None,
) -> dict:
    req: dict = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": text}],
            }
        ],
        "generationConfig": generation_config,
    }
    if system_instruction is not None:
        req["systemInstruction"] = system_instruction
    if safety_settings is not None:
        req["safetySettings"] = safety_settings
    if labels:
        req["labels"] = labels
    return req


def write_jsonl_and_manifest(
    entries: list[tuple[Path, str]],
    work_dir: Path,
    *,
    generation_config: dict,
    system_instruction: dict | None,
    safety_settings: list | None,
    labels: dict[str, str] | None,
) -> tuple[Path, Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = work_dir / "requests.jsonl"
    manifest_path = work_dir / "manifest.json"
    folder_map_path = work_dir / KEY_ALIGN_FOLDER_MAP_FILENAME
    manifest_rows: list[dict] = []
    folder_to_keys: dict[str, list[str]] = {}
    total_bytes = 0
    with open(jsonl_path, "w", encoding="utf-8") as out:
        for line_index, (path, key) in enumerate(entries):
            text = path.read_text(encoding="utf-8")
            if not text.strip():
                print(f"Warning: empty file skipped: {path}", file=sys.stderr)
                continue
            row = {
                "key": key,
                "request": build_request_line(
                    text,
                    generation_config=generation_config,
                    system_instruction=system_instruction,
                    safety_settings=safety_settings,
                    labels=labels,
                ),
            }
            line = json.dumps(row, ensure_ascii=False) + "\n"
            out.write(line)
            total_bytes += len(line.encode("utf-8"))
            manifest_rows.append(
                {
                    "line_index": len(manifest_rows),
                    "key": key,
                    "source_path": str(path),
                }
            )
            folder_tag = path.parent.name
            folder_to_keys.setdefault(folder_tag, []).append(key)
    if total_bytes > 1024 * 1024 * 1024:
        print(
            f"Warning: JSONL size ~{total_bytes // (1024*1024)} MiB (Vertex GCS limit 1 GiB).",
            file=sys.stderr,
        )
    if not manifest_rows:
        raise ValueError("All .txt files were empty; nothing to write.")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest_rows, mf, ensure_ascii=False, indent=2)
    with open(folder_map_path, "w", encoding="utf-8") as mf:
        json.dump(
            {k: folder_to_keys[k] for k in sorted(folder_to_keys)},
            mf,
            ensure_ascii=False,
            indent=2,
        )
    meta_path = work_dir / "generation_params.json"
    meta = {
        "generationConfig": generation_config,
        "systemInstruction": system_instruction,
        "safetySettings": safety_settings,
        "labels": labels,
    }
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, indent=2)
    return jsonl_path, manifest_path, folder_map_path


def save_vertex_batch_job_ref(
    work_dir: Path,
    job_name: str,
    *,
    model: str,
    src_uri: str,
    dest_prefix: str,
) -> tuple[Path, Path]:
    """
    Ghi job mới nhất (ghi đè) + append một dòng lịch sử JSONL (không ghi đè).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    name = job_name.strip()
    latest = work_dir / DEFAULT_VERTEX_LATEST_JOB_FILE
    latest.write_text(name + "\n", encoding="utf-8")
    hist = work_dir / DEFAULT_VERTEX_JOB_HISTORY_JSONL
    row = {
        "written_at": datetime.now(timezone.utc).isoformat(),
        "job_name": name,
        "model": model,
        "src_uri": src_uri,
        "dest_prefix": dest_prefix,
    }
    with open(hist, "a", encoding="utf-8") as hf:
        hf.write(json.dumps(row, ensure_ascii=False) + "\n")
    return latest, hist


def apply_credentials(credentials_path: str | None) -> None:
    if credentials_path:
        p = str(Path(credentials_path).expanduser().resolve())
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Credentials file not found: {p}")
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = p


def gcs_upload_files(
    credentials_path: str,
    bucket_name: str,
    uploads: list[tuple[str, str]],
    project: str | None,
    *,
    transfer_timeout_s: float = DEFAULT_GCS_TRANSFER_TIMEOUT_S,
) -> None:
    from google.cloud import storage
    from google.cloud.storage.retry import DEFAULT_RETRY
    from google.oauth2 import service_account

    creds = service_account.Credentials.from_service_account_file(credentials_path)
    client = storage.Client(project=project, credentials=creds)
    bucket = client.bucket(bucket_name)
    retry = DEFAULT_RETRY.with_deadline(transfer_timeout_s)
    for local_path, object_name in uploads:
        blob = bucket.blob(object_name)
        blob.upload_from_filename(
            local_path,
            timeout=transfer_timeout_s,
            retry=retry,
        )
        print(f"Uploaded gs://{bucket_name}/{object_name}")


def make_vertex_client():
    from google import genai
    from google.genai.types import HttpOptions

    os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "true")
    return genai.Client(http_options=HttpOptions(api_version="v1"))


def _is_transient_vertex_error(exc: Exception) -> bool:
    """
    Nhận diện lỗi Vertex tạm thời (quota backend/internal/unavailable/timeout) để retry.
    """
    msg = str(exc).lower()
    transient_markers = (
        "500",
        "internal",
        "unavailable",
        "deadline",
        "timeout",
        "quota",
        "overloaded",
        "retry",
    )
    return any(m in msg for m in transient_markers)


def _call_with_vertex_retry(
    func: Callable[[], Any],
    *,
    op_name: str,
    max_retries: int = DEFAULT_VERTEX_API_MAX_RETRIES,
    base_delay_s: float = DEFAULT_VERTEX_API_RETRY_BASE_SECONDS,
    max_delay_s: float = DEFAULT_VERTEX_API_RETRY_MAX_SECONDS,
) -> Any:
    """
    Retry cho call Vertex API dễ lỗi tạm thời.
    """
    attempt = 0
    while True:
        try:
            return func()
        except Exception as exc:
            if attempt >= max_retries or not _is_transient_vertex_error(exc):
                raise
            # Exponential backoff + jitter để giảm áp lực lên quota service.
            delay = min(max_delay_s, base_delay_s * (2**attempt))
            delay *= 1.0 + random.uniform(0.0, 0.25)
            print(
                f"[WARN] {op_name} lỗi tạm thời ({type(exc).__name__}): {exc}. "
                f"Retry {attempt + 1}/{max_retries} sau {delay:.1f}s...",
                file=sys.stderr,
            )
            time.sleep(delay)
            attempt += 1


def submit_batch_job(
    *,
    model: str,
    src_gcs_uri: str,
    dest_gcs_prefix: str,
    display_name: str | None,
) -> str:
    from google.genai.types import CreateBatchJobConfig

    client = make_vertex_client()
    config_kw: dict = {"dest": dest_gcs_prefix}
    if display_name:
        config_kw["display_name"] = display_name
    job = _call_with_vertex_retry(
        lambda: client.batches.create(
            model=model,
            src=src_gcs_uri,
            config=CreateBatchJobConfig(**config_kw),
        ),
        op_name="submit_batch_job",
    )
    name = job.name
    print(f"Created batch job: {name}")
    return name


def poll_batch_job(job_name: str, interval_s: int) -> None:
    from google.genai.types import JobState

    client = make_vertex_client()
    terminal = {
        JobState.JOB_STATE_SUCCEEDED,
        JobState.JOB_STATE_FAILED,
        JobState.JOB_STATE_CANCELLED,
        JobState.JOB_STATE_EXPIRED,
        JobState.JOB_STATE_PARTIALLY_SUCCEEDED,
    }
    while True:
        job = _call_with_vertex_retry(
            lambda: client.batches.get(name=job_name),
            op_name="poll_batch_job.get",
        )
        state = job.state
        print(f"Job state: {state}")
        if state in terminal:
            if state == JobState.JOB_STATE_FAILED and job.error:
                print(f"Error: {job.error}", file=sys.stderr)
            break
        time.sleep(interval_s)


def gcs_download_prefix(
    credentials_path: str,
    bucket_name: str,
    prefix: str,
    local_dir: Path,
    project: str | None,
    *,
    transfer_timeout_s: float = DEFAULT_GCS_TRANSFER_TIMEOUT_S,
) -> None:
    from google.cloud import storage
    from google.cloud.storage.retry import DEFAULT_RETRY
    from google.oauth2 import service_account

    creds = service_account.Credentials.from_service_account_file(credentials_path)
    client = storage.Client(project=project, credentials=creds)
    bucket = client.bucket(bucket_name)
    prefix = prefix.strip("/")
    local_dir.mkdir(parents=True, exist_ok=True)
    retry = DEFAULT_RETRY.with_deadline(transfer_timeout_s)
    for blob in client.list_blobs(bucket_name, prefix=prefix + "/" if prefix else prefix):
        if blob.name.endswith("/"):
            continue
        rel = blob.name[len(prefix) + 1 :] if prefix else blob.name
        dest = local_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(
            str(dest),
            timeout=transfer_timeout_s,
            retry=retry,
        )
        print(f"Downloaded gs://{bucket_name}/{blob.name} -> {dest}")


_JSON_FENCE_RE = re.compile(
    r"^```(?:json)?\s*\r?\n?(.*?)\r?\n?```\s*$",
    re.DOTALL | re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedBatchLine:
    """Một dòng JSONL kết quả batch Vertex (Cloud Storage)."""

    key: str | None
    status: str
    text: str
    data: Any | None
    raw: dict[str, Any]
    # Khi có text model nhưng json.loads (sau gỡ fence) lỗi — dùng cho log map-results.
    json_parse_error: str | None = None


def _strip_json_fences(text: str) -> str:
    t = text.strip()
    m = _JSON_FENCE_RE.match(t)
    return m.group(1).strip() if m else t


def _parse_model_json_text(raw_t: str) -> tuple[Any | None, str | None]:
    """
    Parse nội dung JSON từ model (đã gỡ markdown fence nếu có).

    Thứ tự: ``json.loads`` chuẩn; nếu lỗi và đã cài ``json-repair`` thì sửa chuỗi rồi load lại.
    Trả về ``(data, None)`` hoặc ``(None, message)``.
    """
    try:
        return json.loads(raw_t), None
    except json.JSONDecodeError as e:
        err = str(e)
    if _json_repair_json is None:
        return None, err
    try:
        fixed = _json_repair_json(raw_t)
        if not isinstance(fixed, str):
            fixed = str(fixed)
        return json.loads(fixed), None
    except Exception as e2:
        return None, f"{err}; json-repair: {e2}"


def extract_vertex_response_text(response: Any) -> str:
    """Gom text từ response.candidates[].content.parts[].text (REST batch output)."""
    if not isinstance(response, dict):
        return ""
    cands = response.get("candidates")
    if not isinstance(cands, list):
        return ""
    parts_out: list[str] = []
    for c in cands:
        if not isinstance(c, dict):
            continue
        content = c.get("content")
        if not isinstance(content, dict):
            continue
        parts = content.get("parts")
        if not isinstance(parts, list):
            continue
        for p in parts:
            if isinstance(p, dict):
                t = p.get("text")
                if t:
                    parts_out.append(str(t))
    return "".join(parts_out)


def parse_vertex_batch_output_line_obj(obj: dict[str, Any]) -> ParsedBatchLine:
    """
    Parse một object JSON (một dòng file kết quả batch).

    Theo tài liệu Vertex: thành công thì `status` rỗng và nội dung model trong `response`;
    lỗi thì `status` có chuỗi mô tả, `response` có thể rỗng.
    """
    raw_key = obj.get("key")
    key = str(raw_key) if raw_key is not None else None
    st = obj.get("status")
    status_s = str(st).strip() if st is not None else ""
    err = obj.get("error")
    if err is not None and not status_s:
        status_s = str(err).strip()
    response = obj.get("response")
    text = extract_vertex_response_text(response) if isinstance(response, dict) else ""
    data: Any | None = None
    json_parse_error: str | None = None
    if not status_s and text.strip():
        raw_t = _strip_json_fences(text)
        data, json_parse_error = _parse_model_json_text(raw_t)
    return ParsedBatchLine(
        key=key,
        status=status_s,
        text=text,
        data=data,
        raw=obj,
        json_parse_error=json_parse_error,
    )


def build_align_json_payload(parsed: ParsedBatchLine) -> Any:
    """Nội dung ghi vào file align: mảng/object JSON hoặc envelope lỗi."""
    if parsed.status:
        return {
            "vertex_batch_status": parsed.status,
            "model_text": parsed.text,
        }
    if parsed.data is not None:
        return parsed.data
    if parsed.text.strip():
        return {"_unparsed_model_text": parsed.text}
    return []


def iter_vertex_result_jsonl_files(
    results_dir: Path,
    *,
    newest_job_output_only: bool = True,
) -> list[Path]:
    """
    Liệt kê *.jsonl dưới ``results_dir``.

    Vertex tải mỗi job vào một thư mục con (vd. ``prediction-model-.../predictions.jsonl``).
    Mặc định chỉ lấy thư mục **mới nhất** (theo mtime file .jsonl) để không trộn job cũ với
    ``key_align_folder_map.json`` hiện tại. ``newest_job_output_only=False`` → mọi .jsonl.
    """
    if not results_dir.is_dir():
        return []
    found = [p for p in results_dir.rglob("*.jsonl") if p.is_file()]
    if not found:
        return []
    if not newest_job_output_only:
        return sorted(found)

    by_parent: dict[Path, list[Path]] = {}
    for p in found:
        by_parent.setdefault(p.parent, []).append(p)

    def parent_newest_mtime(parent: Path) -> float:
        return max(x.stat().st_mtime for x in by_parent[parent])

    best_parent = max(by_parent.keys(), key=parent_newest_mtime)
    return sorted(by_parent[best_parent])


def map_vertex_batch_lines(
    results_dir: Path,
    *,
    resolve_dest: Callable[[str, str], Path | None],
    dry_run: bool = False,
    newest_job_output_only: bool = True,
) -> dict[str, int]:
    """
    Đọc *.jsonl dưới `results_dir`; `resolve_dest(batch_key, stem)` trả về path ghi hoặc None.
    """
    stats = {
        "lines_read": 0,
        "jsonl_files": 0,
        "written": 0,
        "skipped_no_key": 0,
        "skipped_missing_target": 0,
        "skipped_bad_json": 0,
        "unparsed_model_json": 0,
    }
    jsonl_files = iter_vertex_result_jsonl_files(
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
                parsed = parse_vertex_batch_output_line_obj(obj)
                if not parsed.key:
                    stats["skipped_no_key"] += 1
                    continue
                try:
                    stem = align_json_stem_from_batch_key(parsed.key)
                except ValueError:
                    stats["skipped_no_key"] += 1
                    continue
                dest = resolve_dest(parsed.key, stem)
                if dest is None:
                    stats["skipped_missing_target"] += 1
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                payload = build_align_json_payload(parsed)
                if (
                    isinstance(payload, dict)
                    and "_unparsed_model_text" in payload
                ):
                    stats["unparsed_model_json"] += 1
                    err = parsed.json_parse_error or "không rõ (thiếu lỗi parse?)"
                    if len(err) > 160:
                        err = err[:157] + "..."
                    print(
                        f"[WARN] map-results: không parse được JSON từ model → "
                        f"_unparsed_model_text, key={parsed.key} stem={stem} → {dest}\n"
                        f"         lỗi: {err}",
                        file=sys.stderr,
                    )
                if not dry_run:
                    dest.write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                stats["written"] += 1
    return stats


def map_vertex_batch_jsonl_to_align_folder(
    results_dir: Path,
    *,
    date_tag: str,
    align_json_root: Path | None = None,
    create_missing: bool = False,
    dry_run: bool = False,
    newest_job_output_only: bool = True,
) -> dict[str, int]:
    """
    Ghi vào một thư mục ``align_{date_tag}/`` dưới ``align_json_root``.

    `stem` = align_json_stem_from_batch_key(key). Mặc định chỉ ghi nếu file đích đã tồn tại;
    create_missing=True thì tạo file mới trong thư mục đó.
    """
    align_dir = align_translate_results_dir(date_tag, align_json_root=align_json_root)

    def resolve_dest(_batch_key: str, stem: str) -> Path | None:
        dest = align_dir / f"{stem}.json"
        if dest.is_file():
            return dest
        if create_missing:
            return dest
        return None

    return map_vertex_batch_lines(
        results_dir,
        resolve_dest=resolve_dest,
        dry_run=dry_run,
        newest_job_output_only=newest_job_output_only,
    )


def map_vertex_batch_jsonl_with_folder_map(
    results_dir: Path,
    key_to_folder: dict[str, str],
    align_json_root: Path,
    *,
    create_missing: bool = False,
    dry_run: bool = False,
    newest_job_output_only: bool = True,
) -> dict[str, int]:
    """
    Mỗi batch key → folder tag từ key_align_folder_map → ghi ``align_{tag}/{stem}.json``.
    """
    root = align_json_root.expanduser().resolve()

    def resolve_dest(batch_key: str, stem: str) -> Path | None:
        folder_tag = key_to_folder.get(batch_key)
        if folder_tag is None:
            return None
        align_dir = align_translate_results_dir(folder_tag, align_json_root=root)
        dest = align_dir / f"{stem}.json"
        if dest.is_file():
            return dest
        if create_missing:
            return dest
        return None

    return map_vertex_batch_lines(
        results_dir,
        resolve_dest=resolve_dest,
        dry_run=dry_run,
        newest_job_output_only=newest_job_output_only,
    )


def run_map_results(args: argparse.Namespace, work_dir: Path) -> None:
    tagged_work_dir = (work_dir / DEFAULT_WORK_DIR_GCS).resolve()
    preferred_work_dir = tagged_work_dir if tagged_work_dir.is_dir() else work_dir
    if args.results_dir:
        results_dir = Path(args.results_dir).expanduser().resolve()
    else:
        default_results = (work_dir / "results").resolve()
        tagged_results = (preferred_work_dir / "results").resolve()
        if default_results.is_dir():
            results_dir = default_results
        elif tagged_results.is_dir():
            results_dir = tagged_results
        else:
            results_dir = tagged_results
    align_root = Path(args.align_json_root).expanduser().resolve()
    newest_only = not args.all_results_jsonl
    used_jsonl = iter_vertex_result_jsonl_files(
        results_dir,
        newest_job_output_only=newest_only,
    )
    try:
        rels = [str(p.relative_to(results_dir)) for p in used_jsonl]
    except ValueError:
        rels = [str(p) for p in used_jsonl]
    print("JSONL dùng cho map:", ", ".join(rels) if rels else "(không có file)")

    map_path = (
        Path(args.key_align_folder_map).expanduser().resolve()
        if args.key_align_folder_map
        else (
            (preferred_work_dir / KEY_ALIGN_FOLDER_MAP_FILENAME).resolve()
            if (preferred_work_dir / KEY_ALIGN_FOLDER_MAP_FILENAME).is_file()
            else (work_dir / KEY_ALIGN_FOLDER_MAP_FILENAME).resolve()
        )
    )

    if not map_path.is_file():
        raise SystemExit(
            f"Không thấy {KEY_ALIGN_FOLDER_MAP_FILENAME} tại {map_path}. "
            "Hãy truyền --key-align-folder-map PATH hoặc chạy --full/--local-json để script tự tạo file map."
        )

    key_to_folder = load_batch_key_to_folder_tag(map_path)
    stats = map_vertex_batch_jsonl_with_folder_map(
        results_dir,
        key_to_folder,
        align_root,
        create_missing=args.create_missing_json,
        dry_run=args.dry_run_map,
        newest_job_output_only=newest_only,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Folder map:  {map_path}")
    print(f"Align root:  {align_root}")
    print(f"Results dir: {results_dir}")
    return


def parse_args() -> argparse.Namespace:
    epilog = """
Environment (Vertex + SA):
  conda activate s2t
  export GOOGLE_CLOUD_PROJECT=your-project
  export GOOGLE_CLOUD_LOCATION=global
  export GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json
  # or pass --credentials

Example:
  python gemini_align_call.py --local-json
  python gemini_align_call.py --full --credentials ~/keys/sa.json
  python gemini_align_call.py --full --map-after-full --credentials ~/keys/sa.json
  python gemini_align_call.py --map-results --dry-run-map
    → --work-dir có key_align_folder_map.json (tạo khi --local-json hoặc --full)
"""
    d = get_default_batch_config()
    g = d["generation"]
    p = argparse.ArgumentParser(
        description="Vertex batch: gom .txt → JSONL, tùy chọn chạy full pipeline tới khi có kết quả.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--local-json",
        action="store_const",
        const="local",
        dest="pipeline_mode",
        help="Chỉ tạo requests.jsonl + manifest.json + generation_params.json dưới --work-dir.",
    )
    mode.add_argument(
        "--full",
        action="store_const",
        const="full",
        dest="pipeline_mode",
        help=(
            "Build + upload GCS + submit batch + poll + tải output về --work-dir/results/. "
            "Thêm --map-after-full để sau khi tải xong chạy luôn map → align *.json."
        ),
    )
    mode.add_argument(
        "--map-results",
        action="store_const",
        const="map",
        dest="pipeline_mode",
        help=(
            "Parse *.jsonl trong --results-dir; map key → file .json (ưu tiên "
            "key_align_folder_map.json trong --work-dir)."
        ),
    )
    p.add_argument(
        "--folders",
        nargs="*",
        default=list(d["folders"]),
        metavar="DIR",
        help=(
            "Một hoặc nhiều folder *.txt; gom chung thành một batch (default: DEFAULT_PROMPT_FOLDERS). "
            "Basename phải unique giữa các folder hoặc dùng --key-prefix-parent."
        ),
    )
    p.add_argument(
        "--folders-file",
        type=str,
        default=None,
        help="File with one folder path per line (UTF-8).",
    )
    p.add_argument(
        "--credentials",
        type=str,
        default=DEFAULT_CREDENTIALS_PATH,
        help="Service Account JSON key path; sets GOOGLE_APPLICATION_CREDENTIALS (mặc định: DEFAULT_CREDENTIALS_PATH).",
    )
    p.add_argument(
        "--project",
        type=str,
        default=DEFAULT_PROJECT_ID,
        help="GCP project id (mặc định: DEFAULT_PROJECT_ID, env GOOGLE_CLOUD_PROJECT, hoặc SA JSON).",
    )
    p.add_argument(
        "--location",
        type=str,
        default=os.environ.get("GOOGLE_CLOUD_LOCATION", d["location"]),
        help="Vertex location (default: env GOOGLE_CLOUD_LOCATION or global).",
    )
    p.add_argument("--bucket", type=str, default=d["bucket"], help="GCS bucket name.")
    p.add_argument(
        "--gcs-transfer-timeout",
        type=float,
        default=DEFAULT_GCS_TRANSFER_TIMEOUT_S,
        metavar="SEC",
        help=(
            "Giới hạn thời gian (giây) cho mỗi thao tác upload/download GCS (chunk resumable). "
            "Tăng nếu TimeoutError/RetryError khi đẩy requests.jsonl lớn hoặc mạng chậm (mặc định 1800)."
        ),
    )
    p.add_argument(
        "--work-dir",
        type=str,
        default=str(Path.cwd() / d["work_dir_name"]),
        help=(
            "Thư mục gốc lưu artifact local. --local-json/--full sẽ ghi vào subfolder "
            f"{DEFAULT_WORK_DIR_GCS} bên trong --work-dir."
        ),
    )
    p.add_argument(
        "--input-object",
        type=str,
        default=d["input_object"],
        help="Object path in bucket for uploaded JSONL (no gs:// prefix).",
    )
    p.add_argument(
        "--manifest-object",
        type=str,
        default=None,
        help="Object path for manifest.json (default: same dir as input, manifest.json).",
    )
    p.add_argument(
        "--output-prefix",
        type=str,
        default=d["output_prefix"],
        help="GCS prefix for batch output (under bucket, trailing slash recommended).",
    )
    p.add_argument("--model", type=str, default=d["model"], help="Vertex model id.")
    gen = p.add_argument_group(
        "generation / model",
        "Maps to request.generationConfig (camelCase). See Vertex inference reference.",
    )
    gen.add_argument(
        "--temperature",
        type=float,
        default=g["temperature"],
        help="generationConfig.temperature",
    )
    gen.add_argument(
        "--max-output-tokens",
        type=int,
        default=g["max_output_tokens"],
        help="generationConfig.maxOutputTokens",
    )
    gen.add_argument(
        "--top-p",
        type=float,
        default=None,
        dest="top_p",
        metavar="FLOAT",
        help="generationConfig.topP (omit if not set).",
    )
    gen.add_argument(
        "--top-k",
        type=int,
        default=None,
        dest="top_k",
        metavar="INT",
        help="generationConfig.topK (omit if not set).",
    )
    gen.add_argument(
        "--candidate-count",
        type=int,
        default=None,
        dest="candidate_count",
        metavar="INT",
        help="generationConfig.candidateCount",
    )
    gen.add_argument(
        "--presence-penalty",
        type=float,
        default=None,
        dest="presence_penalty",
        metavar="FLOAT",
        help="generationConfig.presencePenalty",
    )
    gen.add_argument(
        "--frequency-penalty",
        type=float,
        default=None,
        dest="frequency_penalty",
        metavar="FLOAT",
        help="generationConfig.frequencyPenalty",
    )
    gen.add_argument(
        "--stop-sequence",
        action="append",
        default=None,
        dest="stop_sequences",
        metavar="STR",
        help="Repeatable; generationConfig.stopSequences.",
    )
    gen.add_argument(
        "--response-mime-type",
        type=str,
        default=None,
        dest="response_mime_type",
        metavar="MIME",
        help='e.g. application/json for structured output (generationConfig.responseMimeType).',
    )
    gen.add_argument(
        "--response-schema-json",
        type=str,
        default=None,
        dest="response_schema_path",
        metavar="PATH",
        help="JSON file → generationConfig.responseSchema (OpenAPI-like schema object).",
    )
    gen.add_argument(
        "--seed",
        type=int,
        default=None,
        help="generationConfig.seed",
    )
    gen.add_argument(
        "--response-logprobs",
        action="store_true",
        help="Set generationConfig.responseLogprobs true.",
    )
    gen.add_argument(
        "--logprobs",
        type=int,
        default=None,
        metavar="INT",
        help="generationConfig.logprobs (top logprobs to return).",
    )
    gen.add_argument(
        "--audio-timestamp",
        action="store_true",
        help="Set generationConfig.audioTimestamp true.",
    )
    gen.add_argument(
        "--media-resolution",
        type=str,
        default=None,
        metavar="VAL",
        help="generationConfig.mediaResolution: HIGH, MEDIUM, or LOW.",
    )
    gen.add_argument(
        "--response-modality",
        action="append",
        default=None,
        dest="response_modalities",
        metavar="ENUM",
        help="Repeatable; generationConfig.responseModalities (e.g. TEXT, IMAGE on image models).",
    )
    gen.add_argument(
        "--thinking-budget",
        type=int,
        default=g.get("thinking_budget"),
        dest="thinking_budget",
        metavar="INT",
        help="generationConfig.thinkingConfig.thinkingBudget (default: generation trong get_default_batch_config).",
    )
    gen.add_argument(
        "--thinking-level",
        type=str,
        default=g.get("thinking_level"),
        dest="thinking_level",
        metavar="LEVEL",
        help="generationConfig.thinkingConfig.thinkingLevel (default: generation trong get_default_batch_config).",
    )
    gen.add_argument(
        "--generation-config-json",
        type=str,
        default=None,
        dest="generation_config_json_path",
        metavar="PATH",
        help="Merge a JSON object into generationConfig (overrides same keys after CLI build).",
    )
    req_ex = p.add_argument_group(
        "request extras",
        "Optional fields on each GenerateContentRequest (same for every line in the batch).",
    )
    req_ex.add_argument(
        "--system-instruction-file",
        type=str,
        default=None,
        metavar="PATH",
        help="UTF-8 text file → systemInstruction.parts[0].text (role in JSON is fixed).",
    )
    req_ex.add_argument(
        "--system-instruction",
        type=str,
        default=None,
        metavar="TEXT",
        help="Inline system instruction text (prefer file for long text).",
    )
    req_ex.add_argument(
        "--safety-settings-json",
        type=str,
        default=None,
        metavar="PATH",
        help="JSON array → request.safetySettings (HarmCategory / threshold per Vertex doc).",
    )
    req_ex.add_argument(
        "--label",
        action="append",
        default=None,
        dest="labels_raw",
        metavar="KEY=VALUE",
        help="Repeatable; request.labels (metadata).",
    )
    p.add_argument(
        "--key-prefix-parent",
        action="store_true",
        help="Prefix key with parent folder name to avoid collisions.",
    )
    p.add_argument(
        "--job-display-name",
        type=str,
        default=None,
        help="Optional display name for the batch job (--full).",
    )
    p.add_argument(
        "--poll-interval",
        type=int,
        default=d["poll_interval_seconds"],
        help="Giãn cách giữa mỗi lần hỏi trạng thái job (--full).",
    )
    p.add_argument(
        "--map-after-full",
        action="store_true",
        help=(
            "Chỉ với --full: sau khi tải kết quả batch về --work-dir/results, chạy tiếp "
            "bước giống --map-results (key_align_folder_map.json, --align-json-root, ...)."
        ),
    )
    p.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="(--map-results) Thư mục chứa *.jsonl kết quả batch (mặc định: --work-dir/results).",
    )
    p.add_argument(
        "--all-results-jsonl",
        action="store_true",
        help=(
            "(--map-results) Đọc mọi *.jsonl dưới --results-dir. "
            "Mặc định chỉ thư mục job mới nhất (tránh trộn batch cũ / key khác map)."
        ),
    )
    p.add_argument(
        "--key-align-folder-map",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "(--map-results) File JSON {folder: [keys]} (mặc định: --work-dir/"
            f"{KEY_ALIGN_FOLDER_MAP_FILENAME} nếu tồn tại)."
        ),
    )
    p.add_argument(
        "--align-json-root",
        type=str,
        default=str(DEFAULT_ALIGN_JSON_ROOT),
        help="(--map-results) Thư mục cha chứa các folder align_*.",
    )
    p.add_argument(
        "--create-missing-json",
        action="store_true",
        help=(
            "(--map-results) Tạo file .json mới nếu chưa có (trong align_* tương ứng map)."
        ),
    )
    p.add_argument(
        "--dry-run-map",
        action="store_true",
        help="(--map-results) Chỉ in thống kê, không ghi file.",
    )
    return p.parse_args()


def prepare_generation_cli(args: argparse.Namespace) -> None:
    """Load JSON paths into attributes used by build_generation_config."""
    if args.generation_config_json_path:
        loaded = load_json_file(args.generation_config_json_path)
        if not isinstance(loaded, dict):
            raise SystemExit("--generation-config-json must be a JSON object.")
        args.generation_config_json = loaded
    else:
        args.generation_config_json = None

    if args.response_schema_path:
        args.response_schema = load_json_file(args.response_schema_path)
    else:
        args.response_schema = None


def build_system_instruction(args: argparse.Namespace) -> dict | None:
    text: str | None = None
    if args.system_instruction_file:
        p = Path(args.system_instruction_file).expanduser().resolve()
        text = p.read_text(encoding="utf-8")
    elif args.system_instruction:
        text = args.system_instruction
    if text is None or not str(text).strip():
        return None
    return {"role": "user", "parts": [{"text": str(text).strip()}]}


def load_safety_settings(path: str) -> list:
    data = load_json_file(path)
    if not isinstance(data, list):
        raise SystemExit("--safety-settings-json must be a JSON array.")
    return data


def parse_labels(raw: list[str] | None) -> dict[str, str] | None:
    if not raw:
        return None
    out: dict[str, str] = {}
    for item in raw:
        if "=" not in item:
            raise SystemExit(f"Invalid --label (expected KEY=VALUE): {item!r}")
        k, _, v = item.partition("=")
        out[k.strip()] = v.strip()
    return out or None


def resolve_folders(args: argparse.Namespace) -> list[str]:
    folders = list(args.folders)
    if args.folders_file:
        path = Path(args.folders_file).expanduser().resolve()
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    folders.append(line)
    if not folders:
        raise SystemExit(
            "Chưa có folder nào: đặt 'folders' trong get_default_batch_config(), "
            "hoặc truyền --folders / --folders-file."
        )
    return folders


def create_run_dir_from_date_tag(base_work_dir: Path, date_tag: str) -> Path:
    """
    Dùng 1 tag cố định làm tên folder run cho artifact local.
    """
    base_work_dir.mkdir(parents=True, exist_ok=True)
    run_dir = base_work_dir / date_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def join_gcs_path(prefix: str, child: str) -> str:
    base = prefix.strip("/")
    leaf = child.strip("/")
    if not base:
        return leaf
    if not leaf:
        return base
    return f"{base}/{leaf}"


def main() -> None:
    args = parse_args()
    base_work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir = base_work_dir
    if getattr(args, "map_after_full", False) and args.pipeline_mode != "full":
        raise SystemExit("--map-after-full chỉ dùng kèm --full (không dùng với --local-json / --map-results).")
    if args.pipeline_mode == "map":
        run_map_results(args, work_dir)
        return
    run_tag = DEFAULT_WORK_DIR_GCS
    work_dir = create_run_dir_from_date_tag(base_work_dir, run_tag)
    print(f"Run dir: {work_dir}")

    folders = resolve_folders(args)
    local_only = args.pipeline_mode == "local"

    prepare_generation_cli(args)
    generation_config = build_generation_config(args)
    system_instruction = build_system_instruction(args)
    safety_settings = (
        load_safety_settings(args.safety_settings_json)
        if args.safety_settings_json
        else None
    )
    labels = parse_labels(args.labels_raw)

    entries = collect_txt_entries(folders, key_prefix_parent=args.key_prefix_parent)
    if not entries:
        raise SystemExit("No .txt files found.")
    check_duplicate_keys(entries)
    jsonl_path, manifest_path, folder_map_path = write_jsonl_and_manifest(
        entries,
        work_dir,
        generation_config=generation_config,
        system_instruction=system_instruction,
        safety_settings=safety_settings,
        labels=labels,
    )
    print(f"Wrote {jsonl_path}")
    print(f"Wrote {manifest_path}")
    print(f"Wrote {folder_map_path}")
    print(f"Wrote {work_dir / 'generation_params.json'}")

    if local_only:
        return

    cred_path = args.credentials or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if not cred_path:
        raise SystemExit(
            "Chế độ --full cần --credentials hoặc biến môi trường GOOGLE_APPLICATION_CREDENTIALS."
        )
    apply_credentials(cred_path)

    project = args.project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not project and cred_path:
        project = load_service_account_project(cred_path)
    if project:
        os.environ["GOOGLE_CLOUD_PROJECT"] = project
    if args.location:
        os.environ["GOOGLE_CLOUD_LOCATION"] = args.location

    input_object = join_gcs_path(run_tag, args.input_object)
    manifest_object = args.manifest_object
    if manifest_object is None:
        parent = Path(input_object).parent
        manifest_object = (
            "manifest.json"
            if str(parent) in (".", "")
            else str(parent / "manifest.json").replace("\\", "/")
        )
    else:
        manifest_object = join_gcs_path(run_tag, manifest_object)

    bucket = args.bucket
    src_uri = f"gs://{bucket}/{input_object}"
    output_prefix = join_gcs_path(run_tag, args.output_prefix)
    dest_prefix = f"gs://{bucket}/{output_prefix}"

    cred_path = os.environ["GOOGLE_APPLICATION_CREDENTIALS"]
    mp = Path(manifest_object)
    gen_meta_object = (
        "generation_params.json"
        if str(mp.parent) in (".", "")
        else str(mp.parent / "generation_params.json").replace("\\", "/")
    )
    map_object = (
        KEY_ALIGN_FOLDER_MAP_FILENAME
        if str(mp.parent) in (".", "")
        else str(mp.parent / KEY_ALIGN_FOLDER_MAP_FILENAME).replace("\\", "/")
    )
    uploads = [
        (str(work_dir / "requests.jsonl"), input_object),
        (str(work_dir / "manifest.json"), manifest_object),
        (str(work_dir / KEY_ALIGN_FOLDER_MAP_FILENAME), map_object),
        (str(work_dir / "generation_params.json"), gen_meta_object),
    ]
    gcs_upload_files(
        cred_path,
        bucket,
        uploads,
        project,
        transfer_timeout_s=args.gcs_transfer_timeout,
    )

    job_name = submit_batch_job(
        model=args.model,
        src_gcs_uri=src_uri,
        dest_gcs_prefix=dest_prefix,
        display_name=args.job_display_name,
    )
    latest_p, hist_p = save_vertex_batch_job_ref(
        work_dir,
        job_name,
        model=args.model,
        src_uri=src_uri,
        dest_prefix=dest_prefix,
    )
    print(
        f"Job mới nhất → {latest_p} (ghi đè mỗi lần submit). "
        f"Lịch sử append → {hist_p}"
    )

    poll_batch_job(job_name, args.poll_interval)

    prefix = output_prefix.strip("/")
    gcs_download_prefix(
        cred_path,
        bucket,
        prefix,
        work_dir / "results",
        project,
        transfer_timeout_s=args.gcs_transfer_timeout,
    )
    print(f"Kết quả batch đã tải về: {work_dir / 'results'}")
    print("--- map kết quả → align *.json ---")
    run_map_results(args, work_dir)


if __name__ == "__main__":
    main()
