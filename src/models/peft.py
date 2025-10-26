from peft import LoraConfig, TaskType


def build_peft_config(
    model_name: str,
    rank: int,
    alpha: int,
    dropout: float,
    use_dora: bool,
) -> LoraConfig:
    normalized = model_name.lower()
    if "umt5" in normalized or "t5" in normalized:
        task_type = TaskType.SEQ_2_SEQ_LM
        target_modules = ["q", "v"]
    elif "gemma" in normalized:
        task_type = TaskType.CAUSAL_LM
        target_modules = ["q_proj", "v_proj"]
    else:
        raise ValueError(f"Unsupported model name for PEFT: {model_name}")

    config_kwargs = {
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "bias": "none",
        "target_modules": target_modules,
        "task_type": task_type,
    }

    if use_dora:
        config_kwargs["use_dora"] = True

    return LoraConfig(**config_kwargs)
