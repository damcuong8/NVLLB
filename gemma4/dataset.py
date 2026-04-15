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

def format_to_messages(audio_array: Any, transcript: str):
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
        {
            "role": "assistant",
            "content": [{"type": "text", "text": str(transcript)}],
        },
    ]


def format_teacher_messages(english_text: str, transcript: str):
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
        {
            "role": "assistant",
            "content": [{"type": "text", "text": str(transcript)}],
        },
    ]


class Gemma4S2TDataset(Dataset):
    def __init__(
        self,
        excel_path: str | list[str] | None = None,
        csv_path: str | None = None,
        audio_col: str = "Audio_path",
        vie_col: str = "Tiếng Việt",
        eng_col: str = "Tiếng Anh",
        target_sr: int = 16000,
        mono: bool = True,
        max_audio_length: int | None = None,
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

        if audio_col not in self.df.columns:
            raise ValueError(f"Missing audio column: {audio_col}")
        if self.vie_col not in self.df.columns:
            raise ValueError(f"Missing text column: {self.vie_col}")
        if self.eng_col not in self.df.columns:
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
        english_text = str(row[self.eng_col]) if not pd.isna(row[self.eng_col]) else ""
        audio_array = self._load_audio(audio_path)
        student_messages = format_to_messages(audio_array, transcript)
        teacher_messages = format_teacher_messages(english_text, transcript)

        return {
            "messages": student_messages,
            "student_messages": student_messages,
            "teacher_messages": teacher_messages,
        }

class Gemma4S2TDataCollator:
    def __init__(self, processor, enable_thinking: bool = False):
        self.processor = processor
        self.enable_thinking = enable_thinking

    def __call__(self, batch: list[dict[str, Any]]):
        student_messages = [item.get("student_messages", item["messages"]) for item in batch]
        teacher_messages = [item["teacher_messages"] for item in batch]

        student_inputs = self.processor.apply_chat_template(
            student_messages,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            enable_thinking=self.enable_thinking,
        )
        teacher_inputs = self.processor.apply_chat_template(
            teacher_messages,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            enable_thinking=self.enable_thinking,
        )

        pad_token_id = self.processor.tokenizer.pad_token_id
        student_labels = student_inputs["input_ids"].clone()
        teacher_labels = teacher_inputs["input_ids"].clone()
        if pad_token_id is not None:
            student_labels[student_labels == pad_token_id] = -100
            teacher_labels[teacher_labels == pad_token_id] = -100

        collated: dict[str, Any] = {
            "student_labels": student_labels,
            "teacher_labels": teacher_labels,
        }
        for key, value in student_inputs.items():
            collated[f"student_{key}"] = value
        for key, value in teacher_inputs.items():
            collated[f"teacher_{key}"] = value
        return collated