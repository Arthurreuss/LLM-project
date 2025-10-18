from peft import LoraConfig, DoraConfig, TaskType

def get_peft_config(model_type: str, peft_type: str, r: int, alpha: int, dropout: float):
    """Creates a PEFT config based on model and PEFT type."""
    if model_type == "UMT5":
        task_type = TaskType.SEQ_2_SEQ_LM
        target_modules = ["q", "v"]
    elif model_type == "gemma":
        task_type = TaskType.CAUSAL_LM
        target_modules = ["q_proj", "v_proj"]
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    common_args = {
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": dropout,
        "bias": "none",
        "target_modules": target_modules,
        "task_type": task_type,
    }

    if peft_type.lower() == 'lora':
        return LoraConfig(**common_args)
    elif peft_type.lower() == 'dora':
        return DoraConfig(**common_args)
    else:
        raise ValueError(f"Unsupported PEFT type: {peft_type}")
