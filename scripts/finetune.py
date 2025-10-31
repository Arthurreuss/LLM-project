import argparse
import logging
import os
import platform
from datetime import datetime
from typing import Any, Dict, Literal, Tuple

import torch
from datasets import Dataset as HFDataset
from peft import get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from trl import SFTConfig, SFTTrainer

from src.data.dataset import MultiLanguageDataset, SingleLanguageDataset
from src.data.tokenizer import TokenizerProcessor
from src.evaluation.eval import Metrics
from src.utils.load_config import load_config
from src.utils.peft_conf import get_peft_config


def load_and_tokenize_datasets(
    config, emotion_map, model_key, instructions, lang, tokenizer
) -> Tuple[HFDataset, HFDataset, HFDataset]:
    """
    Load train/val/test datasets and tokenize them according to model type.

    For "gemma" (decoder-only) models:
        - Uses TokenizerProcessor._process_decoder_only()
        - Wraps data as dicts for HFDataset.from_dict()

    For "UMT5" (encoder-decoder) models:
        - Uses TokenizerProcessor callable
        - Wraps data as lists for HFDataset.from_list()

    Args:
        config: Global configuration dictionary.
        emotion_map: Mapping from numeric label IDs to emotion strings.
        model_key: Model type identifier ("gemma" or "UMT5").
        instructions: Per-language instruction text mappings.
        lang: Language key or "multi" for multilingual mode.
        tokenizer: Hugging Face tokenizer for the model.

    Returns:
        Tuple containing tokenized train, eval, and test Hugging Face Datasets.
    """
    base_dir = config["clean_data_dir"]
    langs = ["en", "es", "fr", "de", "fi"] if lang == "multi" else [lang]

    def path(split, l):
        return os.path.join(base_dir, f"{l}-projections", f"{split}.tsv")

    def make_dataset(split):
        if lang == "multi":
            paths = {l: path(split, l) for l in langs}
            return MultiLanguageDataset(paths, emotion_map, model_key, instructions)
        return SingleLanguageDataset(
            path(split, lang), lang, emotion_map, model_key, instructions
        )

    train_dataset, eval_dataset, test_dataset = map(
        make_dataset, ["train", "val", "test"]
    )

    if model_key == "gemma":
        processor = TokenizerProcessor(
            tokenizer=tokenizer,
            model_type="decoder_only",
            instructions=config["dataset"]["instructions"],
            max_length=64,
        )
        tokenized_train = HFDataset.from_dict(train_dataset.data).map(
            lambda batch: processor._process_decoder_only(batch),
            batched=True,
            remove_columns=["prompt", "completion"],
        )

        tokenized_eval = HFDataset.from_dict(eval_dataset.data).map(
            lambda batch: processor._process_decoder_only(batch),
            batched=True,
            remove_columns=["prompt", "completion"],
        )

        tokenized_test = HFDataset.from_dict(test_dataset.data).map(
            lambda batch: processor._process_decoder_only(batch),
            batched=True,
            remove_columns=["prompt", "completion"],
        )

    else:
        processor = TokenizerProcessor(
            tokenizer=tokenizer,
            model_type="encoder_decoder",
            instructions=instructions,
            max_length=256,
        )

        tokenized_train = HFDataset.from_list(train_dataset.data).map(
            processor,
            batched=True,
            remove_columns=(["input", "labels"]),
        )
        tokenized_eval = HFDataset.from_list(eval_dataset.data).map(
            processor,
            batched=True,
            remove_columns=(["input", "labels"]),
        )
        tokenized_test = HFDataset.from_list(test_dataset.data).map(
            processor,
            batched=True,
            remove_columns=(["input", "labels"]),
        )

    return tokenized_train, tokenized_eval, tokenized_test


def setup_environment(model_key: str, peft_type: str, lang: str) -> Tuple[
    Dict[str, Any],
    Dict[int, str],
    Dict[str, str],
    str,
    str,
    str,
    torch.dtype,
    Any,
]:
    """
    Set up the environment, logging, and device configuration.

    Args:
        model_key: Model name ("gemma" or "UMT5").
        peft_type: PEFT method ("LoRa" or "DoRA").
        lang: Language key or "multi".

    Returns:
        Tuple containing config, emotion_map, instructions, output_dir, run_name,
        device string, dtype, and quantization_config (or None).
    """
    config = load_config()
    emotion_map, instructions = (
        config["dataset"]["emotion_map"],
        config["dataset"]["instructions"],
    )

    run_name = f"{model_key}-{peft_type}-{lang}-{datetime.now():%Y%m%d_%H%M%S}"
    output_dir = f"results/{model_key}-{peft_type}-{lang}"
    os.makedirs(output_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        filename=f"{output_dir}/{run_name}.txt",
        filemode="w",
    )
    logging.getLogger("trl.trainer.sft_trainer").setLevel(logging.ERROR)

    if torch.cuda.is_available():
        device, torch_dtype = "cuda", torch.bfloat16
    elif torch.backends.mps.is_available():
        device, torch_dtype = "mps", torch.float32
    else:
        device, torch_dtype = "cpu", torch.float32
    logging.info(f"Using device: {device}")

    quantization_config = None
    if platform.system() != "Darwin":
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
        )

    return (
        config,
        emotion_map,
        instructions,
        output_dir,
        run_name,
        device,
        torch_dtype,
        quantization_config,
    )


def create_trainer(
    model_key,
    model,
    tokenizer,
    metrics_computer,
    early_stopping_callback,
    config,
    run_name,
    output_dir,
    tokenized_train,
    tokenized_eval,
) -> Tuple[Any, Any]:
    """
    Create and return a Hugging Face Trainer instance.

    Uses:
        - Seq2SeqTrainer for UMT5
        - SFTTrainer for Gemma

    Args:
        model_key: Model identifier ("UMT5" or "gemma").
        model: Loaded model instance.
        tokenizer: Associated tokenizer.
        metrics_computer: Metrics computation object.
        early_stopping_callback: Callback for early stopping.
        config: Training configuration dict.
        run_name: Unique run identifier.
        output_dir: Directory to save model checkpoints.
        tokenized_train: Tokenized training dataset.
        tokenized_eval: Tokenized evaluation dataset.

    Returns:
        Tuple containing (trainer, training_args)
    """
    common_args = dict(
        output_dir=output_dir,
        num_train_epochs=config["num_train_epochs"],
        learning_rate=config["learning_rate"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_eval_batch_size"],
        warmup_ratio=config["warmup_ratio"],
        weight_decay=config["weight_decay"],
        logging_dir=f"results/logs/{run_name}",
        logging_steps=config["logging_steps"],
        eval_strategy="steps",
        eval_steps=config["eval_steps"],
        save_strategy="steps",
        save_steps=config["save_steps"],
        load_best_model_at_end=True,
        metric_for_best_model="micro_f1",
        greater_is_better=True,
        disable_tqdm=True,
        report_to=["tensorboard"],
        save_total_limit=1,
    )

    if model_key == "UMT5":
        training_args = Seq2SeqTrainingArguments(
            **common_args,
            predict_with_generate=True,
            generation_max_length=32,
        )
        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_eval,
            tokenizer=tokenizer,
            data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
            compute_metrics=metrics_computer.compute_metrics,
            callbacks=[early_stopping_callback],
        )

    elif model_key == "gemma":
        training_args = SFTConfig(
            **common_args,
            completion_only_loss=True,
            fp16=False,
            bf16=True,
            fp16_full_eval=False,
            max_grad_norm=1.0,
            eval_accumulation_steps=config["eval_accumulation_steps"],
            batch_eval_metrics=True,
            remove_unused_columns=False,
        )
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_eval,
            compute_metrics=metrics_computer.compute_metrics,
            processing_class=tokenizer,
            callbacks=[early_stopping_callback],
        )

    return trainer, training_args


def load_model_and_tokenizer(
    model_key: str, config, device, torch_dtype, quantization_config
) -> Tuple[Any, Any]:
    """
    Load model and tokenizer for either Gemma or UMT5.

    Args:
        model_key: Model identifier ("gemma" or "UMT5").
        config: Global configuration dictionary.
        device: Device name ("cuda", "mps", "cpu").
        torch_dtype: Desired torch dtype for the model.
        quantization_config: Optional BitsAndBytesConfig for 4-bit quantization.

    Returns:
        Tuple containing (model, tokenizer)
    """
    if model_key == "gemma":
        model_name = os.getenv("MODEL_PATH", config["gemma_model_name"])
        logging.info(f"Loading GEMMA model from: {model_name}")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=quantization_config, device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id
        return model, tokenizer

    if model_key == "UMT5":
        model_name = os.getenv("MODEL_PATH", config["umt5_model_name"])
        logging.info(f"Loading UMT5 model from: {model_name}")
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            local_files_only=True,
            dtype=torch_dtype,
            quantization_config=quantization_config,
        ).to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        return model, tokenizer


def finetune(
    model_key: Literal["gemma", "UMT5"],
    peft_type: Literal["LoRa", "DoRA"],
    lang: Literal["multi", "en", "es", "fr", "de", "fi"],
) -> None:
    """
    End-to-end fine-tuning entry point.

    Handles environment setup, dataset loading, PEFT configuration,
    training, evaluation, and model saving.

    Args:
        model_key: Model name ("gemma" or "UMT5").
        peft_type: PEFT adapter type ("LoRa" or "DoRA").
        lang: Language key or "multi" for multilingual setup.
    """
    # 1. Setup environment
    (
        config,
        emotion_map,
        instructions,
        output_dir,
        run_name,
        device,
        torch_dtype,
        quantization_config,
    ) = setup_environment(model_key, peft_type, lang)

    # 2. Load model + tokenizer
    model, tokenizer = load_model_and_tokenizer(
        model_key, config, device, torch_dtype, quantization_config
    )

    # 3. Load Datasets
    tokenized_train, tokenized_eval, tokenized_test = load_and_tokenize_datasets(
        config, emotion_map, model_key, instructions, lang, tokenizer
    )

    # 6. Prepare PEFT Model
    peft_config = get_peft_config(
        model_type=model_key,
        peft_type=peft_type,
        r=config["lora_r"],
        alpha=config["lora_alpha"],
        dropout=config["lora_dropout"],
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 7. Prepare Metrics Computer
    metrics_computer = Metrics(
        tokenizer=tokenizer, valid_emotions=list(emotion_map.values())
    )

    # 8. Define Trainer
    early_stopping_callback = EarlyStoppingCallback(
        early_stopping_patience=config["early_stopping_patience"]
    )
    trainer, training_args = create_trainer(
        model_key,
        model,
        tokenizer,
        metrics_computer,
        early_stopping_callback,
        config,
        run_name,
        output_dir,
        tokenized_train,
        tokenized_eval,
    )

    # 9. Train and Evaluate
    trainer.train()

    # 10. Evaluate on Test Set
    logging.info("\n--- Evaluating Best Model on TEST Set ---")
    test_results = trainer.evaluate(
        eval_dataset=tokenized_test, metric_key_prefix="test"
    )

    logging.info(f"Test Metrics: {test_results}")

    # 11. Save final model
    trainer.save_model(os.path.join(output_dir, "final_model"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=["gemma", "UMT5"], required=True)
    parser.add_argument(
        "--peft_type", type=str, choices=["LoRA", "DoRA"], required=True
    )
    parser.add_argument(
        "--lang",
        type=str,
        choices=["multi", "en", "es", "fr", "de", "fi", "test"],
        required=True,
    )
    args = parser.parse_args()
    finetune(args.model, args.peft_type, args.lang)


if __name__ == "__main__":
    main()
