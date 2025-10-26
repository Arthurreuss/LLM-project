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
    """Add prompt/completion fields for decoder-only training."""

    def format_example(example):
        conversation = [
            {"role": "user", "content": example["input_text"]},
            {"role": "assistant", "content": example["target_text"]},
        ]
        prompt_text = tokenizer.apply_chat_template(
            conversation[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )
        assistant_reply = conversation[-1]["content"]
        eos = tokenizer.eos_token or ""
        completion_text = assistant_reply + eos

        example["text"] = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=False,
        )
        example["prompt"] = prompt_text
        example["completion"] = completion_text
        return example

    return dataset.map(
        format_example,
        remove_columns=["language", "emotions"]
    )
