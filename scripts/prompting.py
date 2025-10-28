import logging
import os
from collections import defaultdict

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from src.data.dataset import SingleLanguageDataset
from src.evaluation.eval import Metrics
from src.utils.load_config import load_config

# Local path to your Gemma model snapshot
local_model_path = os.path.expanduser(
    "~/.cache/huggingface/hub/models--google--gemma-3-4b-it/snapshots/093f9f388b31de276ce2de164bdc2081324b9767"
)
cfg = load_config()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filename=f"results/prompting.txt",
    filemode="w",
)

prompts = {
    "zero_shot": "Identify the emotion(s) expressed in the follwing sentence:",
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


# Determine available device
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
model = AutoModelForCausalLM.from_pretrained(local_model_path, torch_dtype=torch_dtype)
model.to(device)

# Step 2: Strategy stacking order
strategy_order = ["zero_shot", "few_shot", "structured", "instruction_based"]

# Step 3: Initialize Metrics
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

# Step 4: Prepare containers
results = defaultdict(list)
datasets = {"en": en_dataset, "de": de_dataset, "fr": fr_dataset}
if device.type != "mps":
    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if device.type == "cuda" else -1,
    )


# Step 5: Inference loop
for lang, dataset in datasets.items():
    for strategy_count in range(1, len(strategy_order) + 1):
        used_strategies = strategy_order[:strategy_count]
        prompt_prefix = "\n\n".join(prompts[s] for s in used_strategies)

        preds, gts = [], []

        for text, label in tqdm(dataset, desc=f"{lang}-{'+'.join(used_strategies)}"):
            prompt = f"{prompt_prefix}\n\n{text}"

            if device.type != "mps":
                outputs = generator(
                    prompt, max_new_tokens=100, do_sample=True, temperature=0.7
                )
                gen_text = outputs[0]["generated_text"]
            else:
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=tokenizer.eos_token_id,
                )
                gen_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

            preds.append(gen_text)
            gts.append(label)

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
