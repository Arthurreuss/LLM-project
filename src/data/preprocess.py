from collections.abc import Callable
from typing import Dict, List

from datasets import Dataset
from transformers import PreTrainedTokenizerBase


def build_encoder_decoder_preprocessor(
    tokenizer: PreTrainedTokenizerBase,
    max_source_length: int,
    max_target_length: int,
) -> Callable[[Dict[str, List[str]]], Dict[str, List[List[int]]]]:
    """Return a batched preprocessing fn for seq2seq models such as mT5."""

    def preprocess(batch: Dict[str, List[str]]) -> Dict[str, List[List[int]]]:
        model_inputs = tokenizer(
            batch["input_text"],
            max_length=max_source_length,
            truncation=True,
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                batch["target_text"],
                max_length=max_target_length,
                truncation=True,
            )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return preprocess


def add_chat_template_column(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
) -> Dataset:
    """Add a `text` column containing chat-formatted prompts for decoder-only models."""

    def format_example(example):
        messages = [
            {"role": "user", "content": example["input_text"]},
            {"role": "assistant", "content": example["target_text"]},
        ]
        example["text"] = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return example

    return dataset.map(format_example, remove_columns=["language", "emotions"])
