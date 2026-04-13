import logging
import os
from typing import Any

import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant that translates audio from Bahnar to Vietnamese text."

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
                {"type": "text", "text": "Please translate this audio from Bahnar to Vietnamese text."},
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
        text_col: str = "Tiếng Việt",
        vie_col: str | None = None,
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
        self.vie_col = vie_col if vie_col is not None else text_col
        self.eng_col = eng_col
        self.target_sr = target_sr
        self.mono = mono

        if audio_col not in self.df.columns:
            raise ValueError(f"Missing audio column: {audio_col}")
        if self.vie_col not in self.df.columns:
            raise ValueError(f"Missing text column: {self.vie_col}")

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
        valid_indices = []
        for idx in range(len(self.df)):
            row = self.df.iloc[idx]
            audio_source = str(row[self.audio_col]).strip()
            audio_path = self._resolve_audio_path(row["_prefix_dir"], audio_source)
            try:
                info = torchaudio.info(audio_path)
                duration_seconds = float(info.num_frames) / float(info.sample_rate)
                if duration_seconds <= max_audio_length:
                    valid_indices.append(idx)
            except Exception:
                continue
        self.df = self.df.iloc[valid_indices].reset_index(drop=True)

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

        return {"messages": format_to_messages(audio_array, transcript)}
