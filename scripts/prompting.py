import logging
import os
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.dataset import SingleLanguageDataset
from src.evaluation.eval import Metrics
from src.utils.load_config import load_config


def promting_baseline() -> None:
    """
    Run a prompting-based baseline evaluation using a local Gemma language model.

    This experiment compares different prompting strategies
    (zero-shot, few-shot, structured, and instruction-based)
    across multiple languages (English, German, French)
    using the same test data and evaluation metrics.

    Process:
        1. Loads the local Gemma model snapshot.
        2. Prepares test datasets for each language.
        3. Defines multiple prompting strategies.
        4. Iteratively evaluates combinations of strategies.
        5. Logs performance metrics (micro-F1, Jaccard).

    Prompting strategies used:
        - zero_shot: Minimal instruction-based prompting
        - few_shot: Adds few labeled examples
        - structured: Enforces structured response format
        - instruction_based: Restricts label choices

    Output:
        Results are logged to `results/prompting.txt`.

    Returns:
        None
    """
    # Local path to your Gemma model snapshot
    cfg = load_config()
    local_model_path = os.getenv("MODEL_PATH", cfg["gemma_model_name"])

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        filename=f"results/prompting.txt",
        filemode="w",
    )

    prompts = {
        "zero_shot": (
            "Identify the emotion(s) expressed in the follwing sentence:\n"
            "Answer concisly \n"
        ),
        "few_shot": (
            "Examples:\n"
            'A: "Stop touching my stuff!" → Anger\n'
            'B: "I hope she likes my gift…" → Joy, Fear\n'
            'C: "Don’t hurt me!" → Fear\n'
        ),
        "structured": (
            "Return results as comma seperated list like:\n" '["Joy", "Fear", ...]\n'
        ),
        "instruction_based": (
            "You may assign multiple labels if needed.\n"
            "Choose only from the following emotions:\n"
            "Anger, Disgust, Fear, Sadness, Joy, Anticipation, Surprise, Trust\n"
        ),
    }
    en_dataset = SingleLanguageDataset(
        path="dataset/clean/en-projections/test.tsv",
        lang="en",
        emotion_map=cfg["dataset"]["emotion_map"],
    )
    de_dataset = SingleLanguageDataset(
        path="dataset/clean/de-projections/test.tsv",
        lang="de",
        emotion_map=cfg["dataset"]["emotion_map"],
    )
    fr_dataset = SingleLanguageDataset(
        path="dataset/clean/fr-projections/test.tsv",
        lang="fr",
        emotion_map=cfg["dataset"]["emotion_map"],
    )

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        torch_dtype = torch.float32
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        torch_dtype = torch.float16
    else:
        device = torch.device("cpu")
        torch_dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(local_model_path)
    model = AutoModelForCausalLM.from_pretrained(
        local_model_path, torch_dtype=torch_dtype
    )
    model.to(device)

    strategy_order = ["zero_shot", "few_shot", "structured", "instruction_based"]

    metrics = Metrics(
        tokenizer,
        valid_emotions=[
            "anger",
            "disgust",
            "fear",
            "sadness",
            "joy",
            "anticipation",
            "surprise",
            "trust",
        ],
    )

    results = defaultdict(list)
    datasets = {"en": en_dataset, "de": de_dataset, "fr": fr_dataset}

    for lang, dataset in datasets.items():
        for strategy_count in range(1, len(strategy_order) + 1):
            used_strategies = strategy_order[:strategy_count]
            prompt_prefix = "\n".join(prompts[s] for s in used_strategies)

            preds, gts = [], []
            dataloader = DataLoader(dataset, batch_size=8)
            for batch in tqdm(dataloader, desc=f"{lang}-{'+'.join(used_strategies)}"):

                texts, labels = batch

                full_prompts = [f"{prompt_prefix}\n\n{text}" for text in texts]

                inputs = tokenizer(
                    full_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(device)

                with torch.no_grad():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=100,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=tokenizer.eos_token_id,
                    )

                decoded_preds = tokenizer.batch_decode(
                    output_ids, skip_special_tokens=True
                )

                preds.extend(decoded_preds)
                gts.extend(labels)

            metrics._decoded_predictions = preds
            metrics._decoded_labels = gts
            score = metrics.compute_metrics(eval_pred=None, compute_result=True)

            strategy_key = "+".join(used_strategies)
            results[strategy_key].append((lang, score))

    for strategy_key, strategy_scores in results.items():
        logging.info(f"\nStrategy: {strategy_key}")
        for lang, score in strategy_scores:
            logging.info(
                f"  - {lang}: F1-micro={score['micro_f1']:.3f} | Jaccard={score['jaccard_index']:.3f}"
            )


if __name__ == "__main__":
    promting_baseline()
