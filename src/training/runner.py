import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict
import json

import torch
from datasets import DatasetDict
from peft import get_peft_model
from transformers import (DataCollatorForSeq2Seq, EarlyStoppingCallback,
                          Seq2SeqTrainer, set_seed)
from trl import SFTTrainer

from src.config import ProjectConfig, load_config
from src.data.datasets import load_datasets
from src.data.preprocess import (add_chat_template_column,
                                 build_encoder_decoder_preprocessor)
from src.evaluation.metrics import build_metrics_fn
from src.models.loader import Backbone, load_backbone
from src.models.peft import build_peft_config
from src.training.arguments import build_seq2seq_args, build_sft_args


def run_training(
    model_key: str,
    adapter_type: str,
    language: str,
    config_path: str | Path = "config.yaml",
    output_root: Path = Path("results"),
) -> Dict[str, float]:

    config = load_config(config_path)
    set_seed(config.seed)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')

    model_key_lower = model_key.lower()
    adapter_lower = adapter_type.lower()
    languages = _resolve_languages(language)

    model_name = _resolve_model_name(model_key_lower, config)
    architecture = "seq2seq" if model_key_lower == "umt5" else "causal"

    model_path = os.getenv("MODEL_PATH", model_name)
    local_only = Path(model_path).exists()
    backbone = load_backbone(
        model_path,
        architecture=architecture,
        load_in_4bit=True,
        local_files_only=local_only,
        device=device
    )
    peft_config = build_peft_config(
        model_name=model_name,
        rank=config.lora_rank,
        alpha=config.lora_alpha,
        dropout=config.lora_dropout,
        use_dora=adapter_lower == "dora",
    )
    model = get_peft_model(backbone.model, peft_config)

    dataset_dict = load_datasets(config.dataset, languages)
    output_dir = output_root / f"{model_key_lower}-{adapter_lower}-{language}"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"{model_key_lower}-{adapter_lower}-{language}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    _configure_logging(output_dir / "training.log")

    metrics_fn = build_metrics_fn(backbone.tokenizer, config.dataset.emotion_labels)
    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=config.training.early_stopping_patience
    )

    if architecture == "seq2seq":
        results = _train_seq2seq(
            dataset_dict,
            backbone,
            model,
            config,
            output_dir,
            run_name,
            metrics_fn,
            early_stopping,
        )
    else:
        results = _train_decoder_only(
            dataset_dict,
            backbone,
            model,
            config,
            output_dir,
            run_name,
            metrics_fn,
            early_stopping,
        )

    out_path = output_dir / "test_metrics.json"
    backbone.tokenizer.save_pretrained(str(out_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    return results


def _train_seq2seq(
    dataset: DatasetDict,
    backbone: Backbone,
    model,
    config: ProjectConfig,
    output_dir: Path,
    run_name: str,
    metrics_fn,
    early_stopping: EarlyStoppingCallback,
) -> Dict[str, float]:
    preprocess = build_encoder_decoder_preprocessor(
        backbone.tokenizer,
        max_source_length=256,
        max_target_length=64,
    )
    columns_to_drop = dataset["train"].column_names
    tokenized = DatasetDict(
        {
            split: split_ds.map(
                preprocess,
                batched=True,
                remove_columns=columns_to_drop,
                desc=f"tokenize {split}",
            )
            for split, split_ds in dataset.items()
        }
    )

    args = build_seq2seq_args(config.training, output_dir, run_name)
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=backbone.tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer=backbone.tokenizer, model=model),
        compute_metrics=metrics_fn,
        callbacks=[early_stopping],
    )

    trainer.train()
    metrics = trainer.predict(tokenized["test"]).metrics
    trainer.save_model(str(output_dir / "final_model"))
    return metrics


def _train_decoder_only(
    dataset: DatasetDict,
    backbone: Backbone,
    model,
    config: ProjectConfig,
    output_dir: Path,
    run_name: str,
    metrics_fn,
    early_stopping: EarlyStoppingCallback,
) -> Dict[str, float]:
    formatted = DatasetDict(
        {
            split: add_chat_template_column(split_ds, backbone.tokenizer)
            for split, split_ds in dataset.items()
        }
    )

    args = build_sft_args(config.training, output_dir, run_name)
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=formatted["train"],
        eval_dataset=formatted["validation"],
        processing_class=backbone.tokenizer,
        compute_metrics=metrics_fn,
        callbacks=[early_stopping],
    )

    trainer.train()
    metrics = trainer.predict(formatted["test"]).metrics
    trainer.save_model(str(output_dir / "final_model"))
    return metrics


def _configure_logging(destination: Path) -> None:
    logging.basicConfig(
        filename=destination,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logging.getLogger().addHandler(logging.StreamHandler())


def _resolve_model_name(model_key: str, config: ProjectConfig) -> str:
    if model_key == "gemma":
        return config.gemma_model_name
    if model_key == "umt5":
        return config.umt5_model_name
    raise ValueError(f"Unsupported model key: {model_key}")


def _resolve_languages(language: str) -> list[str]:
    if language == "multi":
        return ["en", "es", "fr", "de", "fi"]
    return [language]
