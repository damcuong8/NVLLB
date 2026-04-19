import logging
import os
from typing import Any

import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant that translates audio from Bahnar to Vietnamese text."
DEFAULT_TEACHER_SYSTEM_PROMPT = "You are a helpful assistant that translates English text to Vietnamese text."
DEFAULT_AUDIO_USER_PROMPT = "Please translate this audio from Bahnar to Vietnamese text."
DEFAULT_TEXT_USER_PROMPT = "Please translate this English text to Vietnamese text."


def build_student_prompt(audio_array: Any) -> list[dict]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": DEFAULT_SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio_array},
                {"type": "text", "text": DEFAULT_AUDIO_USER_PROMPT},
            ],
        },
    ]


def build_teacher_prompt(english_text: str) -> list[dict]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": DEFAULT_TEACHER_SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"{DEFAULT_TEXT_USER_PROMPT}\n\nEnglish source:\n{english_text}"},
            ],
        },
    ]


class Gemma4S2TDataset(Dataset):
    def __init__(
        self,
        excel_path: str | list[str] | None = None,
        csv_path: str | list[str] | None = None,
        audio_col: str = "Audio_path",
        vie_col: str = "Tiếng Việt",
        eng_col: str = "Tiếng Anh",
        target_sr: int = 16000,
        mono: bool = True,
        max_audio_length: int | None = None,
        enable_kd: bool = True,
    ):
        paths = excel_path if excel_path is not None else csv_path
        if paths is None:
            raise ValueError("Either `excel_path` or `csv_path` must be provided.")

        paths = [paths] if isinstance(paths, str) else list(paths)
        dfs = []
        for path in paths:
            df = pd.read_csv(path)
            df["_prefix_dir"] = os.path.dirname(os.path.abspath(path))
            dfs.append(df)

        self.df = pd.concat(dfs, ignore_index=True)

        self.df[audio_col] = (
            self.df[audio_col]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.replace("\\", "/", regex=False)
        )

        self.audio_col = audio_col
        self.vie_col = vie_col
        self.eng_col = eng_col
        self.target_sr = target_sr
        self.mono = mono
        self.enable_kd = enable_kd

        if audio_col not in self.df.columns:
            raise ValueError(f"Missing audio column: {audio_col}")
        if self.vie_col not in self.df.columns:
            raise ValueError(f"Missing text column: {self.vie_col}")
        if self.enable_kd and self.eng_col not in self.df.columns:
            raise ValueError(f"Missing text column: {self.eng_col}")

        if max_audio_length is not None:
            self._filter_long_audio(max_audio_length)

    def __len__(self):
        return len(self.df)

    def _resolve_audio_path(self, prefix_dir: str, audio_source: str) -> str:
        audio_source = str(audio_source).strip()
        if not audio_source:
            return audio_source

        if os.path.isabs(audio_source):
            return os.path.normpath(audio_source)

        rel = audio_source[2:] if audio_source.startswith("./") else audio_source
        candidate = os.path.normpath(os.path.join(prefix_dir, rel))
        if os.path.exists(candidate):
            return candidate

        tries = 0
        while rel.startswith("../") and tries < 6:
            rel = rel[3:]
            candidate = os.path.normpath(os.path.join(prefix_dir, rel))
            if os.path.exists(candidate):
                return candidate
            tries += 1

        return candidate

    def _filter_long_audio(self, max_audio_length: int):
        if "duration" not in self.df.columns:
            raise ValueError(
                "Missing duration column: `duration`. "
                "Please add duration values to your csv/excel file before filtering."
            )

        durations = pd.to_numeric(self.df["duration"], errors="coerce")
        original_size = len(self.df)
        mask = durations.notna() & (durations <= float(max_audio_length))
        self.df = self.df.loc[mask].reset_index(drop=True)
        logger.info(
            "Filtered long audio by duration column: kept %d/%d rows (max_audio_length=%s).",
            len(self.df),
            original_size,
            max_audio_length,
        )

    def _load_audio(self, path: str):
        waveform, sr = torchaudio.load(path)
        if self.mono and waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, self.target_sr)
        return waveform.squeeze(0).numpy()

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        audio_source = str(row[self.audio_col]).strip()
        audio_path = self._resolve_audio_path(row["_prefix_dir"], audio_source)
        transcript = str(row[self.vie_col]) if not pd.isna(row[self.vie_col]) else ""
        audio_array = self._load_audio(audio_path)

        sample: dict[str, Any] = {
            "prompt": build_student_prompt(audio_array),
            "completion": transcript,
        }
        if self.enable_kd:
            english_text = str(row[self.eng_col]) if not pd.isna(row[self.eng_col]) else ""
            sample["teacher_prompt"] = build_teacher_prompt(english_text)
            sample["teacher_completion"] = transcript
        return sample


class Gemma4S2TDataCollator:
    """Prompt/completion collator for Gemma4 speech-to-text.

    Follows the same principle as Unsloth's ``_collate_prompt_completion``:
    tokenize prompt and completion separately, concatenate, build a
    ``completion_mask`` so that labels are only set on the completion tokens.

    The prompt is tokenized via ``apply_chat_template(tokenize=True)`` so that
    audio features (``input_features``, ``input_features_mask``) are produced
    correctly.  The completion is tokenized with the bare tokenizer (text only).
    """

    IGNORE_INDEX = -100

    def __init__(self, processor, enable_thinking: bool = False, enable_kd: bool = True):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.enable_thinking = enable_thinking
        self.enable_kd = enable_kd
        self._audio_token_id = self.tokenizer.convert_tokens_to_ids("<|audio|>")
        self._pad_token_id = self.tokenizer.pad_token_id or 0
        self._padding_side = self.tokenizer.padding_side

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        prompts = [item["prompt"] for item in batch]
        completions = [item["completion"] for item in batch]
        student = self._collate_prompt_completion(prompts, completions, has_audio=True)

        collated: dict[str, Any] = {"student_labels": student.pop("labels")}
        for k, v in student.items():
            collated[f"student_{k}"] = v

        if self.enable_kd:
            teacher_prompts = [item["teacher_prompt"] for item in batch]
            teacher_completions = [item["teacher_completion"] for item in batch]
            teacher = self._collate_prompt_completion(teacher_prompts, teacher_completions, has_audio=False)
            collated["teacher_labels"] = teacher.pop("labels")
            for k, v in teacher.items():
                collated[f"teacher_{k}"] = v

        return collated

    # ------------------------------------------------------------------
    # Core: tokenize prompt & completion, concat, build labels
    # ------------------------------------------------------------------

    def _collate_prompt_completion(
        self,
        prompts: list[list[dict]],
        completions: list[str],
        has_audio: bool,
    ) -> dict[str, torch.Tensor]:
        prompt_inputs = self._tokenize_prompts(prompts)
        if has_audio:
            prompt_inputs = self._align_audio_tokens(prompt_inputs)

        completion_inputs = self._tokenize_completions(completions)

        p_ids = prompt_inputs["input_ids"]
        c_ids = completion_inputs["input_ids"]
        p_mask = prompt_inputs["attention_mask"]
        c_mask = completion_inputs["attention_mask"]

        input_ids = torch.cat([p_ids, c_ids], dim=1)
        attention_mask = torch.cat([p_mask, c_mask], dim=1)
        completion_mask = torch.cat([torch.zeros_like(p_mask), c_mask], dim=1)

        p_tt = prompt_inputs.get("mm_token_type_ids")
        if p_tt is not None:
            mm_token_type_ids = torch.cat([p_tt, torch.zeros_like(c_mask)], dim=1)
        else:
            mm_token_type_ids = None

        input_ids, attention_mask, completion_mask, mm_token_type_ids = self._flush_padding(
            input_ids, attention_mask, completion_mask, mm_token_type_ids,
        )

        labels = input_ids.clone()
        labels[attention_mask == 0] = self.IGNORE_INDEX
        labels[completion_mask == 0] = self.IGNORE_INDEX

        out: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if mm_token_type_ids is not None:
            out["mm_token_type_ids"] = mm_token_type_ids
        for k in ("input_features", "input_features_mask"):
            if k in prompt_inputs:
                out[k] = prompt_inputs[k]
        return out

    # ------------------------------------------------------------------
    # Tokenization
    # ------------------------------------------------------------------

    def _tokenize_prompts(self, prompts: list[list[dict]]) -> dict[str, torch.Tensor]:
        return self.processor.apply_chat_template(
            prompts,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=self.enable_thinking,
            processor_kwargs={"padding": True},
        )

    def _tokenize_completions(self, completions: list[str]) -> dict[str, torch.Tensor]:
        texts = [c + self.tokenizer.eos_token for c in completions]
        return self.tokenizer(
            texts,
            padding=True,
            padding_side="right",
            return_tensors="pt",
            add_special_tokens=False,
        )

    # ------------------------------------------------------------------
    # Audio-token alignment (prompt only)
    # ------------------------------------------------------------------

    def _align_audio_tokens(self, batch_inputs: dict) -> dict:
        if "input_features_mask" not in batch_inputs:
            return batch_inputs

        mask = batch_inputs["input_features_mask"].clone()
        for _ in range(2):
            mask = mask[:, ::2]

        has_tt = "mm_token_type_ids" in batch_inputs
        new_ids, new_attn, new_tt = [], [], []

        for i in range(batch_inputs["input_ids"].size(0)):
            actual = int(mask[i].sum().item())
            row_ids = batch_inputs["input_ids"][i].tolist()
            row_attn = batch_inputs["attention_mask"][i].tolist()
            row_tt = batch_inputs["mm_token_type_ids"][i].tolist() if has_tt else None

            audio_pos = [p for p, t in enumerate(row_ids) if t == self._audio_token_id]
            n = len(audio_pos)

            if n > actual:
                for p in reversed(audio_pos[actual:]):
                    row_ids.pop(p)
                    row_attn.pop(p)
                    if row_tt is not None:
                        row_tt.pop(p)
            elif n < actual:
                insert = (audio_pos[-1] + 1) if n > 0 else 1
                tt_val = row_tt[audio_pos[0]] if (row_tt is not None and n > 0) else 0
                for _ in range(actual - n):
                    row_ids.insert(insert, self._audio_token_id)
                    row_attn.insert(insert, 1)
                    if row_tt is not None:
                        row_tt.insert(insert, tt_val)

            new_ids.append(row_ids)
            new_attn.append(row_attn)
            if row_tt is not None:
                new_tt.append(row_tt)

        max_len = max(len(s) for s in new_ids)
        left_pad = self._padding_side == "left"

        def pad_rows(rows, pad_val):
            out = []
            for row in rows:
                diff = max_len - len(row)
                if left_pad:
                    out.append([pad_val] * diff + row)
                else:
                    out.append(row + [pad_val] * diff)
            return out

        device = batch_inputs["input_ids"].device
        batch_inputs["input_ids"] = torch.tensor(pad_rows(new_ids, self._pad_token_id), dtype=torch.long, device=device)
        batch_inputs["attention_mask"] = torch.tensor(pad_rows(new_attn, 0), dtype=torch.long, device=device)
        if has_tt:
            batch_inputs["mm_token_type_ids"] = torch.tensor(pad_rows(new_tt, 0), dtype=torch.long, device=device)
        return batch_inputs

    # ------------------------------------------------------------------
    # Flush concatenated tensors to tokenizer default padding side
    # ------------------------------------------------------------------

    def _flush_padding(self, input_ids, attention_mask, completion_mask, mm_token_type_ids):
        """Re-distribute padding to the tokenizer's default side after concat.

        After cat(left-padded-prompt, right-padded-completion) padding can end
        up on both sides.  This moves all padding to one side consistently.
        """
        B, L = input_ids.shape
        left_pad = self._padding_side == "left"

        new_ids = torch.full_like(input_ids, self._pad_token_id)
        new_attn = torch.zeros_like(attention_mask)
        new_comp = torch.zeros_like(completion_mask)
        new_tt = torch.zeros_like(mm_token_type_ids) if mm_token_type_ids is not None else None

        for i in range(B):
            valid = attention_mask[i].bool()
            n = int(valid.sum().item())
            src_ids = input_ids[i][valid]
            src_comp = completion_mask[i][valid]
            src_tt = mm_token_type_ids[i][valid] if mm_token_type_ids is not None else None

            if left_pad:
                start = L - n
            else:
                start = 0

            new_ids[i, start:start + n] = src_ids
            new_attn[i, start:start + n] = 1
            new_comp[i, start:start + n] = src_comp
            if new_tt is not None and src_tt is not None:
                new_tt[i, start:start + n] = src_tt

        return new_ids, new_attn, new_comp, new_tt
