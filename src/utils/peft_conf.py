from peft import LoraConfig, TaskType


def get_peft_config(
    model_type: str, peft_type: str, r: int, alpha: int, dropout: float
) -> LoraConfig:
    """
    Create and return a PEFT (Parameter-Efficient Fine-Tuning) configuration
    for either LoRA or DoRA, depending on the model type and PEFT type.

    Args:
        model_type (str):
            Type of base model. Must be one of:
            - "UMT5" for sequence-to-sequence language models
            - "gemma" for causal language models

        peft_type (str):
            Type of PEFT method to use. Must be either:
            - "lora"
            - "dora"

        r (int):
            Rank of the LoRA/DoRA decomposition (number of low-rank dimensions).

        alpha (int):
            Scaling factor (LoRA alpha) applied to the low-rank adaptation.

        dropout (float):
            Dropout probability applied within LoRA/DoRA adapters.

    Returns:
        LoraConfig:
            A configured LoRA/DoRA PEFT configuration object ready to be
            passed to the PEFT model wrapper.

    Raises:
        ValueError:
            If `model_type` or `peft_type` are unsupported.
    """
    if model_type == "UMT5":
        task_type = TaskType.SEQ_2_SEQ_LM
        target_modules = ["q", "v"]
    elif model_type == "gemma":
        task_type = TaskType.CAUSAL_LM
        target_modules = ["q_proj", "v_proj"]
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    peft_config_args = {
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "bias": "none",
        "target_modules": target_modules,
        "task_type": task_type,
    }

    if peft_type.lower() == "dora":
        peft_config_args["use_dora"] = True
    elif peft_type.lower() != "lora":
        raise ValueError(f"Unsupported PEFT type: {peft_type}")

    return LoraConfig(**peft_config_args)
