from pathlib import Path

import torch
from transformers import Seq2SeqTrainingArguments
from trl import SFTConfig

from src.config import TrainingConfig


def build_seq2seq_args(
    training_cfg: TrainingConfig,
    output_dir: Path,
    run_name: str,
) -> Seq2SeqTrainingArguments:
    return Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        run_name=run_name,
        num_train_epochs=training_cfg.num_train_epochs,
        learning_rate=training_cfg.learning_rate,
        per_device_train_batch_size=training_cfg.per_device_train_batch_size,
        per_device_eval_batch_size=training_cfg.per_device_eval_batch_size,
        warmup_ratio=training_cfg.warmup_ratio,
        weight_decay=training_cfg.weight_decay,
        logging_dir=str(output_dir / "logs"),
        logging_steps=training_cfg.logging_steps,
        eval_strategy="steps",
        eval_steps=training_cfg.eval_steps,
        save_strategy="steps",
        save_steps=training_cfg.save_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_micro_f1",
        greater_is_better=True,
        predict_with_generate=True,
        generation_max_length=32,
        disable_tqdm=True,
        report_to=["tensorboard"],
        batch_eval_metrics=True,
        remove_unused_columns=False
    )


def build_sft_args(
    training_cfg: TrainingConfig,
    output_dir: Path,
    run_name: str,
) -> SFTConfig:
    return SFTConfig(
        output_dir=str(output_dir),
        run_name=run_name,
        do_train=True,
        do_eval=True,
        max_length=256,
        num_train_epochs=training_cfg.num_train_epochs,
        learning_rate=training_cfg.learning_rate,
        per_device_train_batch_size=training_cfg.per_device_train_batch_size,
        per_device_eval_batch_size=training_cfg.per_device_eval_batch_size,
        warmup_ratio=training_cfg.warmup_ratio,
        weight_decay=training_cfg.weight_decay,
        logging_dir=str(output_dir / "logs"),
        logging_strategy="steps",
        logging_steps=training_cfg.logging_steps,
        eval_strategy="steps",
        eval_steps=training_cfg.eval_steps,
        save_strategy="steps",
        save_steps=training_cfg.save_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_micro_f1",
        greater_is_better=True,
        bf16=torch.cuda.is_available(),
        disable_tqdm=True,
        report_to=["tensorboard"],
        eval_accumulation_steps=training_cfg.eval_accumulation_steps,
        packing=False,
        batch_eval_metrics=True,
        completion_only_loss=True,
        remove_unused_columns=False
    )
