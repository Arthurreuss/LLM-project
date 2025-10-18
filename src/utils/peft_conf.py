from peft import LoraConfig, TaskType

def get_peft_config(model_type: str, peft_type: str, r: int, alpha: int, dropout: float):
    """Creates a PEFT config for LoRA or DoRA."""
    
    if model_type.lower() == "google/umt5-xl":
        task_type = TaskType.SEQ_2_SEQ_LM
        target_modules = ["q", "v"]
    elif model_type.lower() == "google/gemma-3-4b-it":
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

    if peft_type.lower() == 'dora':
        peft_config_args["use_dora"] = True
    elif peft_type.lower() != 'lora':
        raise ValueError(f"Unsupported PEFT type: {peft_type}")

    return LoraConfig(**peft_config_args)
