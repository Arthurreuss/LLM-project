from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import yaml


@dataclass
class DatasetConfig:
    clean_data_dir: Path
    emotion_map: Dict[int, str]
    instructions: Dict[str, str]
    split: Dict[str, float]

    @property
    def emotion_labels(self) -> List[str]:
        return list(self.emotion_map.values())


@dataclass
class TrainingConfig:
    num_train_epochs: int
    learning_rate: float
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    weight_decay: float
    warmup_ratio: float
    logging_steps: int
    save_steps: int
    eval_steps: int
    eval_accumulation_steps: int
    early_stopping_patience: int


@dataclass
class ProjectConfig:
    gemma_model_name: str
    umt5_model_name: str
    seed: int
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    dataset: DatasetConfig
    training: TrainingConfig


def load_config(path: str | Path = "config.yaml") -> ProjectConfig:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    dataset_cfg = DatasetConfig(
        clean_data_dir=Path(raw["clean_data_dir"]),
        emotion_map={int(k): v for k, v in raw["dataset"]["emotion_map"].items()},
        instructions=raw["dataset"]["instructions"],
        split=raw["dataset"].get("split", {}),
    )

    training_cfg = TrainingConfig(
        num_train_epochs=raw["num_train_epochs"],
        learning_rate=raw["learning_rate"],
        per_device_train_batch_size=raw["per_device_train_batch_size"],
        per_device_eval_batch_size=raw["per_device_eval_batch_size"],
        weight_decay=raw["weight_decay"],
        warmup_ratio=raw["warmup_ratio"],
        logging_steps=raw["logging_steps"],
        save_steps=raw["save_steps"],
        eval_steps=raw["eval_steps"],
        eval_accumulation_steps=raw["eval_accumulation_steps"],
        early_stopping_patience=raw["early_stopping_patience"],
    )

    return ProjectConfig(
        gemma_model_name=raw["gemma_model_name"],
        umt5_model_name=raw["umt5_model_name"],
        seed=raw["seed"],
        lora_rank=raw["lora_r"],
        lora_alpha=raw["lora_alpha"],
        lora_dropout=raw["lora_dropout"],
        dataset=dataset_cfg,
        training=training_cfg,
    )
