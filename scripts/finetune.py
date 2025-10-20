import argparse
import logging
import os
import platform
from datetime import datetime
from typing import Literal

import torch
from datasets import Dataset as HFDataset
from peft import get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    GenerationConfig,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from trl import SFTConfig, SFTTrainer

from src.data.dataset import MultiLanguageDataset, SingleLanguageDataset
from src.data.tokenizer import TokenizerProcessor
from src.evaluation.eval import Metrics
from src.utils.load_config import load_config
from src.utils.peft_conf import get_peft_config


def train(
    model_key: Literal["gemma", "UMT5"],
    peft_type: Literal["LoRa", "DoRA"],
    lang: Literal["multi", "en", "es", "fr", "de", "fi"],
):
    # 1. Load Configuration
    config = load_config()
    emotion_map = config["dataset"]["emotion_map"]
    instructions = config["dataset"]["instructions"]
    output_dir = f"results/{model_key}-{peft_type}-{lang}"
    run_name = (
        f"{model_key}-{peft_type}-{lang}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    os.makedirs(output_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        filename=f"{output_dir}/{run_name}.txt",
        filemode="w",
    )
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if torch.cuda.is_available():
        device = "cuda"
        torch_dtype = torch.bfloat16
    elif torch.backends.mps.is_available():
        device = "mps"
        torch_dtype = torch.float32
    else:
        device = "cpu"
        torch_dtype = torch.float32
    logging.info(f"Using device: {device}")

    if platform.system() == "Darwin":
        quantization_config = None
    else:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(load_in_4bit=True)

    # 2. Load Model and Tokenizer
    if model_key == "gemma":
        model_name = config["gemma_model_name"]
        model_path = os.getenv("MODEL_PATH", model_name)
        logging.info(f"Loading GEMMA model from: {model_path}")

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch_dtype,
            quantization_config=quantization_config,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id
        model.generation_config = GenerationConfig(max_new_tokens=32)

    elif model_key == "UMT5":
        model_name = config["umt5_model_name"]
        model_path = os.getenv("MODEL_PATH", model_name)
        logging.info(f"Loading UMT5 model from: {model_path}")
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch_dtype,
            quantization_config=quantization_config,
        )
        model.to(device)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        processor = TokenizerProcessor(
            tokenizer=tokenizer,
            model_type="encoder_decoder",
            instructions=instructions,
            max_length=64,
        )

    # 3. Load Datasets
    if lang == "multi":
        lang_codes = ["en", "es", "fr", "de", "fi"]
        train_paths = {
            lang: os.path.join(
                config["clean_data_dir"], f"{lang}-projections", "train.tsv"
            )
            for lang in lang_codes
        }
        eval_paths = {
            lang: os.path.join(
                config["clean_data_dir"], f"{lang}-projections", "val.tsv"
            )
            for lang in lang_codes
        }
        test_paths = {
            lang: os.path.join(
                config["clean_data_dir"], f"{lang}-projections", "test.tsv"
            )
            for lang in lang_codes
        }

        train_dataset = MultiLanguageDataset(
            train_paths, emotion_map, model_key, instructions
        )
        eval_dataset = MultiLanguageDataset(
            eval_paths, emotion_map, model_key, instructions
        )
        test_dataset = MultiLanguageDataset(
            test_paths, emotion_map, model_key, instructions
        )
    elif lang in ["en", "es", "fr", "de", "fi"]:
        train_path = os.path.join(
            config["clean_data_dir"], f"{lang}-projections", "train.tsv"
        )
        eval_path = os.path.join(
            config["clean_data_dir"], f"{lang}-projections", "val.tsv"
        )
        test_path = os.path.join(
            config["clean_data_dir"], f"{lang}-projections", "test.tsv"
        )
        train_dataset = SingleLanguageDataset(
            train_path, lang, emotion_map, model_key, instructions
        )
        eval_dataset = SingleLanguageDataset(
            eval_path, lang, emotion_map, model_key, instructions
        )
        test_dataset = SingleLanguageDataset(
            test_path, lang, emotion_map, model_key, instructions
        )

    if model_key == "gemma":
        hf_train_dataset = HFDataset.from_dict(train_dataset.data)
        hf_eval_dataset = HFDataset.from_dict(eval_dataset.data)
        hf_test_dataset = HFDataset.from_dict(test_dataset.data)

        def format_and_tokenize(example):
            full_text = (
                f"<s>[INST] {example['prompt']} [/INST] {example['completion']} </s>"
            )
            return tokenizer(full_text, truncation=True, max_length=1024)

        # Map the function to pre-tokenize everything
        tokenized_train_dataset = hf_train_dataset.map(format_and_tokenize)
        tokenized_eval_dataset = hf_eval_dataset.map(format_and_tokenize)
        tokenized_test_dataset = hf_test_dataset.map(format_and_tokenize)
    elif model_key == "UMT5":
        hf_train_dataset = HFDataset.from_list(train_dataset.data)
        hf_eval_dataset = HFDataset.from_list(eval_dataset.data)
        hf_test_dataset = HFDataset.from_list(test_dataset.data)

        tokenized_train = hf_train_dataset.map(
            processor, batched=True, remove_columns=hf_train_dataset.column_names
        )
        tokenized_eval = hf_eval_dataset.map(
            processor, batched=True, remove_columns=hf_eval_dataset.column_names
        )
        tokenized_test = hf_test_dataset.map(
            processor, batched=True, remove_columns=hf_test_dataset.column_names
        )

    # 6. Prepare PEFT Model
    peft_config = get_peft_config(
        model_type=model_name,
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

    # 8. Define Training Arguments
    early_stopping_callback = EarlyStoppingCallback(
        early_stopping_patience=config["early_stopping_patience"]
    )
    if model_key == "UMT5":
        training_args = Seq2SeqTrainingArguments(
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
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            predict_with_generate=True,  # Seq2Seq-specific
            generation_max_length=32,
            report_to=["tensorboard"],
            disable_tqdm=True,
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
            completion_only_loss=True,
            output_dir=output_dir,
            num_train_epochs=config["num_train_epochs"],
            learning_rate=config["learning_rate"],
            per_device_train_batch_size=config["per_device_train_batch_size"],
            per_device_eval_batch_size=config["per_device_eval_batch_size"],
            warmup_ratio=config["warmup_ratio"],
            weight_decay=config["weight_decay"],
            logging_dir=f"results/logs/{run_name}",
            report_to=["tensorboard"],
            logging_steps=config["logging_steps"],
            eval_strategy="steps",
            eval_steps=config["eval_steps"],
            fp16_full_eval=False,
            save_strategy="steps",
            save_steps=config["save_steps"],
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            fp16=False,
            bf16=True,
            max_grad_norm=1.0,
            disable_tqdm=True,
            eval_accumulation_steps=config["eval_accumulation_steps"],
            dataloader_num_workers=8,
        )
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train_dataset,
            eval_dataset=tokenized_eval_dataset,
            compute_metrics=metrics_computer.compute_metrics,
            processing_class=tokenizer,
            callbacks=[early_stopping_callback],
        )

    # 9. Train and Evaluate
    trainer.train()

    # 10. Evaluate on Test Set
    logging.info("\n--- Evaluating Best Model on TEST Set ---")
    if model_key == "UMT5":
        test_results = trainer.predict(tokenized_test)
    elif model_key == "gemma":
        test_set = trainer._prepare_dataset(
            hf_test_dataset,
            tokenizer,
            training_args,
            training_args.packing,
            None,
            "test",
        )
        test_results = trainer.predict(test_set)

    logging.info("Test Metrics:")
    logging.info(test_results.metrics)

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
        choices=["multi", "en", "es", "fr", "de", "fi"],
        required=True,
    )
    args = parser.parse_args()
    train(args.model, args.peft_type, args.lang)


if __name__ == "__main__":
    main()
