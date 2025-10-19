import argparse
import os
import platform
from typing import Literal

import torch
import yaml
from datasets import Dataset as HFDataset
from peft import get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    TrainingArguments,
)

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

    if platform.system() == "Darwin":
        quantization_config = None
    else:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    if model_key == "gemma":
        model_name = config["gemma_model_name"]
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=quantization_config, device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.pad_token = tokenizer.eos_token
        processor = TokenizerProcessor(
            tokenizer=tokenizer,
            model_type="decoder_only",
            instructions=config["dataset"]["instructions"],
            max_length=128,
        )
    elif model_key == "UMT5":  # UMT5
        model_name = config["umt5_model_name"]
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, quantization_config=quantization_config, device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        processor = TokenizerProcessor(
            tokenizer=tokenizer,
            model_type="encoder_decoder",
            instructions=config["dataset"]["instructions"],
            max_length=128,
        )
    else:
        raise ValueError(f"Unknown model_name: {model_key}")

    emotion_map = config["dataset"]["emotion_map"]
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

        train_dataset = MultiLanguageDataset(lang_paths, emotion_map)
        eval_dataset = MultiLanguageDataset(eval_paths, emotion_map)
    elif lang in ["en", "es", "fr", "de", "fi"]:
        train_path = os.path.join(
            config["clean_data_dir"], f"{lang}-projections", "train.tsv"
        )
        eval_path = os.path.join(
            config["clean_data_dir"], f"{lang}-projections", "val.tsv"
        )
        train_dataset = SingleLanguageDataset(train_path, lang, emotion_map)
        eval_dataset = SingleLanguageDataset(eval_path, lang, emotion_map)
    else:
        raise ValueError(f"Unsupported language: {lang}")

    hf_train_dataset = HFDataset.from_list(list(train_dataset))
    hf_eval_dataset = HFDataset.from_list(list(eval_dataset))

    tokenized_train = hf_train_dataset.map(
        processor, batched=True, remove_columns=hf_train_dataset.column_names
    )
    tokenized_eval = hf_eval_dataset.map(
        processor, batched=True, remove_columns=hf_eval_dataset.column_names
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

    if model_key == "google/umt5-xl":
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
        training_args = TrainingArguments(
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
            save_strategy="steps",
            save_steps=config["save_steps"],
            load_best_model_at_end=True,
            metric_for_best_model="micro_f1",
            greater_is_better=True,
        )
        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_eval,
            processing_class=tokenizer,
            data_collator=data_collator,
            compute_metrics=metrics_computer.compute_metrics,
        )

    # 9. Train and Evaluate
    print("--- Starting Training ---")
    trainer.train()

    print("\n--- Final Evaluation on Validation Set ---")
    final_metrics = trainer.evaluate()
    print(final_metrics)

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
