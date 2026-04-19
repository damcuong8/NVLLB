import argparse
from pathlib import Path

from trl import SFTConfig, SFTTrainer
from unsloth import FastModel
from unsloth.trainer import UnslothVisionDataCollator

from dataset import Gemma4S2TDataset
from model import ModelLoadConfig, load_base_model
from train_utils import (
    build_eval_dataset,
    eval_sft_kwargs,
    load_config,
    setup_wandb_from_config,
    wandb_run_name_base,
)


def attach_lora_for_audio_and_lm(model, config: dict):
    return FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=False,
        finetune_attention_modules=False,
        finetune_mlp_modules=False,
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        random_state=config["seed"],
        use_rslora=False,
        loftq_config=None,
        target_modules=[
            "all-linear"
        ],
    )


def train(config: dict):
    setup_wandb_from_config(config)
    run_base = wandb_run_name_base(config)

    model, processor = load_base_model(
        ModelLoadConfig(
            model_name=config["model_name"],
            dtype=config.get("dtype"),
            max_seq_length=config["max_seq_length"],
            load_in_4bit=config["load_in_4bit"],
            full_finetuning=config["full_finetuning"],
            cache_dir=config.get("cache_dir"),
        )
    )
    model = attach_lora_for_audio_and_lm(model, config)

    dataset = Gemma4S2TDataset(
        csv_path=config["csv_path"],
        audio_col=config["audio_col"],
        vie_col=config["vie_col"],
        eng_col=config["eng_col"],
        target_sr=int(config["target_sample_rate"]),
    )
    eval_dataset = build_eval_dataset(config)
    eval_kw = eval_sft_kwargs(config, eval_dataset)

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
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
            run_name=f"{run_base}-lora-audio-lm",
            **eval_kw,
        ),
    )
    trainer.train()

    out_dir = f"{config['output_dir']}/gemma4_lora_audio_lm"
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
