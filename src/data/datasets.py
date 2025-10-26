from typing import Dict, Iterable, List

from datasets import DatasetDict, concatenate_datasets, load_dataset

from src.config import DatasetConfig


def load_datasets(
    dataset_cfg: DatasetConfig,
    languages: Iterable[str],
) -> DatasetDict:
    """Load TSV splits per language and return a unified DatasetDict."""
    datasets_per_split: Dict[str, List] = {}
    languages = list(languages)

    for lang in languages:
        lang_ds = _load_language(dataset_cfg, lang)
        for split_name, split_ds in lang_ds.items():
            datasets_per_split.setdefault(split_name, []).append(split_ds)

    merged_splits = {
        split: concatenate_datasets(parts) if len(parts) > 1 else parts[0]
        for split, parts in datasets_per_split.items()
    }

    return DatasetDict(merged_splits)


def _load_language(dataset_cfg: DatasetConfig, language: str) -> DatasetDict:
    base_dir = dataset_cfg.clean_data_dir / f"{language}-projections"
    data_files = {
        "train": str(base_dir / "train.tsv"),
        "validation": str(base_dir / "val.tsv"),
        "test": str(base_dir / "test.tsv"),
    }

    raw = load_dataset(
        "csv",
        data_files=data_files,
        delimiter="\t",
        column_names=["text", "label_ids"],
        keep_in_memory=False,
    )

    emotion_map = dataset_cfg.emotion_map
    instructions = dataset_cfg.instructions

    def enrich(example):
        label_ids = [int(item.strip()) for item in example["label_ids"].split(",")]
        emotions = [emotion_map[idx] for idx in label_ids]
        instruction = instructions.get(language, instructions.get("en", ""))
        example["language"] = language
        example["label_ids"] = label_ids
        example["emotions"] = emotions
        example["target_text"] = ", ".join(emotions)
        example["input_text"] = f"{instruction}{example['text']}"
        return example

    return raw.map(enrich, desc=f"format {language} splits")
