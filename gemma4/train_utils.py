"""Shared helpers for training scripts (wandb, paths, etc.)."""

from __future__ import annotations

import os
from typing import Any

import yaml

from dataset import Gemma4S2TDataset


def load_config(config_path: str) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_eval_dataset(config: dict[str, Any]) -> Gemma4S2TDataset | None:
    """Optional validation CSV; same schema as training data."""
    path = config.get("eval_csv_path")
    if not path:
        return None
    return Gemma4S2TDataset(
        csv_path=path,
        audio_col=config["audio_col"],
        vie_col=config.get("vie_col", config["vie_col"]),
        eng_col=config.get("eng_col", config["eng_col"]),
        target_sr=int(config["target_sample_rate"]),
        enable_kd=bool(config.get("enable_kd", True)),
    )


def eval_sft_kwargs(config: dict[str, Any], eval_dataset: Gemma4S2TDataset | None) -> dict[str, Any]:
    """TrainingArguments fields for periodic evaluation."""
    if eval_dataset is None:
        return {}
    return {
        "eval_strategy": "steps",
        "eval_steps": int(config.get("eval_steps", config["save_steps"])),
        "per_device_eval_batch_size": int(
            config.get("per_device_eval_batch_size", config["per_device_train_batch_size"])
        ),
    }


def setup_wandb_from_config(config: dict[str, Any]) -> None:
    """Set W&B env vars from ``config`` when ``report_to`` is ``wandb``."""
    if config.get("report_to") != "wandb":
        return
    wb = config.get("wandb") or {}
    if project := wb.get("project"):
        os.environ["WANDB_PROJECT"] = str(project)
    if entity := wb.get("entity"):
        os.environ["WANDB_ENTITY"] = str(entity)
    # HF Trainer / wandb integration reads run name from TrainingArguments.run_name;
    # WANDB_RUN_NAME can still help if you init wandb outside Trainer.
    if name := wb.get("name"):
        os.environ["WANDB_RUN_NAME"] = str(name)


def wandb_run_name_base(config: dict[str, Any]) -> str:
    """Preferred run name stem: ``wandb.name`` if set, else ``run_name``."""
    wb = config.get("wandb") or {}
    return str(wb.get("name") or config.get("run_name") or "run")
