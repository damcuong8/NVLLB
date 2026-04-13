import argparse
from pathlib import Path
import yaml

from trl import SFTConfig, SFTTrainer
from unsloth.trainer import UnslothVisionDataCollator

from dataset import Gemma4S2TDataset
from model import ModelLoadConfig, load_base_model


def unfreeze_audio_encoder_only(model):
    for param in model.parameters():
        param.requires_grad = False

    audio_key = "audio_tower"
    trainable = 0
    for name, param in model.named_parameters():
        if audio_key in name:
            param.requires_grad = True
            trainable += param.numel()
    return trainable


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train(config: dict):
    model, processor = load_base_model(
        ModelLoadConfig(
            model_name=config["model_name"],
            dtype=config.get("dtype"),
            max_seq_length=config["max_seq_length"],
            load_in_4bit=config["load_in_4bit"],
            full_finetuning=config["full_finetuning"],
        )
    )

    trainable = unfreeze_audio_encoder_only(model)
    if trainable == 0:
        raise RuntimeError(
            "No audio encoder parameters were unfrozen. "
            "Inspect model.named_parameters() and update key mapping."
        )

    dataset = Gemma4S2TDataset(
        csv_path=config["csv_path"],
        audio_col=config["audio_col"],
        text_col=config["text_col"],
        target_sample_rate=config["target_sample_rate"],
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        processing_class=processor.tokenizer,
        data_collator=UnslothVisionDataCollator(model, processor),
        args=SFTConfig(
            per_device_train_batch_size=config["per_device_train_batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            warmup_ratio=config["warmup_ratio"],
            max_steps=config["max_steps"],
            learning_rate=config["learning_rate"],
            logging_steps=config["logging_steps"],
            save_steps=config["save_steps"],
            save_total_limit=config["save_total_limit"],
            optim=config["optim"],
            weight_decay=config["weight_decay"],
            lr_scheduler_type=config["lr_scheduler_type"],
            seed=config["seed"],
            output_dir=config["output_dir"],
            report_to=config["report_to"],
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=config["max_seq_length"],
            run_name=f"{config['run_name']}-full-encoder",
        ),
    )
    trainer.train()

    out_dir = f"{config['output_dir']}/gemma4_full_audio_encoder"
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).with_name("config.yaml")),
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg)
