import argparse
import os
from typing import Literal
import torch
import yaml

from datasets import Dataset as HFDataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from peft import get_peft_model

from src.data.dataset import MultiLanguageDataset, SingleLanguageDataset
from src.evaluation.eval import Metrics
from src.utils.peft_cfg import get_peft_config
from src.utils.load_config import load_config

def train(
        model_name: Literal['baseline', 'unet'],
        peft_type: Literal['LoRa', 'DoRA'],
        langs: Literal['multi', 'en', 'es', 'fr', 'de', 'fi'],
) -> None:
    """
    Dispatch a distributed training job for the specified model.

    Args:

    Returns:
        None
    """

    config = load_config()

    if args.model == 'gemma':
        model_name = config['gemma_model_name']
        model = AutoModelForCausalLM.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        tokenizer.pad_token = tokenizer.eos_token
        processor = DecoderOnlyProcessor(tokenizer, max_input_length=128, max_target_length=32)
    else: # UMT5
        model_name = config['umt5_model_name']
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        processor = EncoderDecoderProcessor(tokenizer, max_input_length=128, max_target_length=32)

    # Load dataset

    emotion_map = config['emotion_map']
    if args.langs == 'multi':
        lang_codes = ['en', 'es', 'fr', 'de', 'fi']
        lang_paths = {lang: os.path.join(config['data_dir'], lang, 'train.tsv') for lang in lang_codes}
        eval_paths = {lang: os.path.join(config['data_dir'], lang, 'validation.tsv') for lang in lang_codes}
        
        train_dataset = MultiLanguageDataset(lang_paths, emotion_map)
        eval_dataset = MultiLanguageDataset(eval_paths, emotion_map)
    else:
        train_path = os.path.join(config['data_dir'], args.langs, 'train.tsv')
        eval_path = os.path.join(config['data_dir'], args.langs, 'validation.tsv')
        train_dataset = SingleLanguageDataset(train_path, args.langs, emotion_map)
        eval_dataset = SingleLanguageDataset(eval_path, args.langs, emotion_map)


    hf_train_dataset = HFDataset.from_list(list(train_dataset))
    hf_eval_dataset = HFDataset.from_list(list(eval_dataset))

    tokenized_train = hf_train_dataset.map(processor, batched=True, remove_columns=hf_train_dataset.column_names)
    tokenized_eval = hf_eval_dataset.map(processor, batched=True, remove_columns=hf_eval_dataset.column_names)

    peft_config = get_peft_config(
        model_type=args.model,
        peft_type=args.peft,
        r=config['lora_r'],
        alpha=config['lora_alpha'],
        dropout=config['lora_dropout']
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()


    get_metrics = Metrics(tokenizer=tokenizer, valid_emotions=list(emotion_map.values()))


    # 7. Define Training Arguments
    output_dir = f"results/{args.model}-{args.peft}-{args.langs}"
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config['num_train_epochs'],
        learning_rate=config['learning_rate'],
        per_device_train_batch_size=config['per_device_train_batch_size'],
        per_device_eval_batch_size=config['per_device_eval_batch_size'],
        warmup_ratio=config['warmup_ratio'],
        weight_decay=config['weight_decay'],
        logging_dir=f"{output_dir}/logs",
        logging_steps=config['logging_steps'],
        evaluation_strategy="steps",
        eval_steps=config['eval_steps'],
        save_strategy="steps",
        save_steps=config['save_steps'],
        load_best_model_at_end=True,
        metric_for_best_model="micro_f1",
        greater_is_better=True,
        predict_with_generate=True, # Important for generation metrics
    )

    # 8. Instantiate Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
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
    parser.add_argument('--model', type=str, choices=['gemma', 'UMT5'], required=True)
    parser.add_argument('--peft-type', type=str, choices=['LoRA', 'DoRA'], required=True)
    parser.add_argument('--langs', type=str, choices=['multi', 'en', 'es', 'fr', 'de', 'fi'], required=True)
    args = parser.parse_args()
    train(args.model, args.peft-type, args.langs)


if __name__ == '__main__':
    main()
