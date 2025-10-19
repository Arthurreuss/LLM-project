import argparse
import os
import platform
from typing import Literal

import torch
from datasets import Dataset as HFDataset
from peft import get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    TrainingArguments,
)

from trl import SFTTrainer, SFTConfig

from src.data.dataset import MultiLanguageDataset, SingleLanguageDataset
from src.data.tokenizer import TokenizerProcessor
from src.evaluation.eval import Metrics
from src.utils.load_config import load_config
from src.utils.peft_conf import get_peft_config


def train(
    model_key: Literal["gemma", "UMT5"],
    peft_type: Literal["LoRa", "DoRA"],
    lang: Literal["multi", "en", "es", "fr", "de", "fi"],
) -> None:
    """

    Args:

    Returns:
        None
    """

    config = load_config()
    # Select device explicitly
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    if device == "cuda":
        torch_dtype = torch.bfloat16
    else:  # mps oder cpu
        torch_dtype = torch.float32
    if platform.system() == "Darwin":
        quantization_config = None
    else:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(load_in_4bit=True)

    print(f"✅ Using device: {device}")


    if model_key == "gemma":
        model_name = config["gemma_model_name"]
        model_path = os.getenv("MODEL_PATH", model_name)
        print(f"Loading GEMMA model from: {model_path}")

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch_dtype,
            quantization_config=quantization_config,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token

    elif model_key == "UMT5":  # UMT5
        model_name = config["umt5_model_name"]
        model_path = os.getenv("MODEL_PATH", model_name)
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
    else:
        raise ValueError(f"Unknown model_name: {model_key}")

    emotion_map = config["dataset"]["emotion_map"]
    instructions = config["dataset"]["instructions"]

    if lang == "multi":
        lang_codes = ["en", "es", "fr", "de", "fi"]
        lang_paths = {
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

        train_dataset = MultiLanguageDataset(lang_paths, emotion_map, model_key, instructions)
        eval_dataset = MultiLanguageDataset(eval_paths, emotion_map, model_key, instructions)
    elif lang in ["en", "es", "fr", "de", "fi"]:
        train_path = os.path.join(
            config["clean_data_dir"], f"{lang}-projections", "train.tsv"
        )
        eval_path = os.path.join(
            config["clean_data_dir"], f"{lang}-projections", "val.tsv"
        )
        train_dataset = SingleLanguageDataset(train_path, lang, emotion_map, model_key, instructions)
        eval_dataset = SingleLanguageDataset(eval_path, lang, emotion_map, model_key, instructions)
    else:
        raise ValueError(f"Unsupported language: {lang}")

    hf_train_dataset = HFDataset.from_dict(train_dataset.data)

    ### REMOVE THIS LATE
    eval_dataset = {"prompt": eval_dataset.data["prompt"][:15], "completion": eval_dataset.data["completion"][:15]}
    print(eval_dataset)
    hf_eval_dataset = HFDataset.from_dict(eval_dataset)

    if model_key == "UMT5":
        tokenized_train = hf_train_dataset.map(
            processor, batched=True, remove_columns=hf_train_dataset.column_names
        )
        tokenized_eval = hf_eval_dataset.map(
            processor, batched=True, remove_columns=hf_eval_dataset.column_names
        )

    # testing dataset

    if lang == "multi":
        test_paths = {
            lang: os.path.join(
                config["clean_data_dir"], f"{lang}-projections", "test.tsv"
            )
            for lang in lang_codes
        }
        test_dataset = MultiLanguageDataset(test_paths, emotion_map, model_key, instructions)
    elif lang in ["en", "es", "fr", "de", "fi"]:
        test_path = os.path.join(
            config["clean_data_dir"], f"{lang}-projections", "test.tsv"
        )
        test_dataset = SingleLanguageDataset(test_path, lang, emotion_map, model_key, instructions)

    hf_test_dataset = HFDataset.from_dict(test_dataset.data)

    if model_key == "UMT5":
        tokenized_test = hf_test_dataset.map(
            processor, batched=True, remove_columns=hf_test_dataset.column_names
        )

    peft_config = get_peft_config(
        model_type=model_name,
        peft_type=peft_type,
        r=config["lora_r"],
        alpha=config["lora_alpha"],
        dropout=config["lora_dropout"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    metrics_computer = Metrics(
        tokenizer=tokenizer, valid_emotions=list(emotion_map.values())
    )

    # 7. Define Training Arguments
    output_dir = f"results/{model_name}-{peft_type}-{lang}"

    if model_key == "UMT5":
        training_args = Seq2SeqTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=config["num_train_epochs"],
            learning_rate=config["learning_rate"],
            per_device_train_batch_size=config["per_device_train_batch_size"],
            per_device_eval_batch_size=config["per_device_eval_batch_size"],
            warmup_ratio=config["warmup_ratio"],
            weight_decay=config["weight_decay"],
            logging_dir=f"{output_dir}/logs",
            logging_steps=config["logging_steps"],
            eval_strategy="steps",
            eval_steps=config["eval_steps"],
            save_strategy="steps",
            save_steps=config["save_steps"],
            load_best_model_at_end=True,
            metric_for_best_model="micro_f1",
            greater_is_better=True,
            predict_with_generate=True,  # Seq2Seq-specific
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
        )
    elif model_key == "gemma":  # gemma
        training_args = SFTConfig(
            completion_only_loss=True,
            output_dir=output_dir,
            num_train_epochs=config["num_train_epochs"],
            learning_rate=config["learning_rate"],
            per_device_train_batch_size=config["per_device_train_batch_size"],
            per_device_eval_batch_size=config["per_device_eval_batch_size"],
            warmup_ratio=config["warmup_ratio"],
            weight_decay=config["weight_decay"],
            logging_dir=f"{output_dir}/logs",
            report_to=["tensorboard"],
            logging_steps=config["logging_steps"],
            eval_strategy="steps",
            eval_steps=config["eval_steps"],
            eval_accumulation_steps=config["eval_accumulation_steps"],
            fp16_full_eval=False,
            save_strategy="steps",
            save_steps=config["save_steps"],
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="micro_f1",
            greater_is_better=True,
            fp16=False,
            bf16=True,
            max_grad_norm=1.0,
            disable_tqdm=True,
        )
        trainer = SFTTrainer(
                model=model,
                args=training_args,
                train_dataset=hf_train_dataset,
                eval_dataset=hf_eval_dataset,
                compute_metrics=metrics_computer.compute_metrics,
                processing_class=tokenizer
            )

    # 9. Train and Evaluate
    trainer.train()

    print("\n--- Evaluating Best Model on TEST Set ---")
    if model_key == "UMT5":
        test_results = trainer.predict(tokenized_test)
    else: # gemma
        test_results = trainer.predict(hf_test_dataset)

    trainer.log(test_results.metrics)

    print("Test Metrics:")
    print(test_results.metrics)

    # Save the final model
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
