from dataclasses import dataclass
from typing import Literal, Tuple

import torch
from transformers import (AutoModelForCausalLM, AutoModelForSeq2SeqLM,
                          AutoTokenizer, PreTrainedModel,
                          PreTrainedTokenizerBase)

Architecture = Literal["causal", "seq2seq"]


@dataclass(frozen=True)
class Backbone:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase


def load_backbone(
    model_name: str,
    architecture: Architecture,
    load_in_4bit: bool = True,
    local_files_only: bool = True,
    device: str = 'cpu'
) -> Backbone:

    if device == 'cuda':
        from transformers import BitsAndBytesConfig
        torch_dtype = torch.bfloat16
        quantization_config = BitsAndBytesConfig(load_in_4bit=load_in_4bit)
    else:
        torch_dtype = torch.float32
        quantization_config = None



    model_cls = AutoModelForSeq2SeqLM if architecture == "seq2seq" else AutoModelForCausalLM
    model = model_cls.from_pretrained(
        model_name,
        dtype=torch_dtype,
        quantization_config=quantization_config,
        local_files_only=local_files_only,
    )
    model.to(device)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        local_files_only=local_files_only,
    )


    if architecture == "causal":
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id

    return Backbone(model=model, tokenizer=tokenizer)
