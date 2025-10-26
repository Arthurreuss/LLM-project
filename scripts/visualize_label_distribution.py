#!/usr/bin/env python3
import csv
from collections import Counter, defaultdict
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt

from src.config import load_config


def load_label_counts(data_dir: str):
    """Load label counts per language and split."""
    data_dir = Path(data_dir)
    label_counts = defaultdict(lambda: defaultdict(Counter))
    all_labels_combined = Counter()

    for lang_dir in data_dir.iterdir():
        if not lang_dir.is_dir():
            continue
        lang = lang_dir.name
        for split_file in ["train.tsv", "val.tsv", "test.tsv"]:
            tsv_path = lang_dir / split_file
            if not tsv_path.exists():
                continue

            with open(tsv_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f, delimiter="\t")
                for row in reader:
                    if len(row) < 2:
                        continue
                    label_str = row[1]
                    labels = [l.strip() for l in label_str.split(",")]
                    label_counts[lang]["all"].update(labels)
                    all_labels_combined.update(labels)
    return label_counts, all_labels_combined


def plot_distribution(
    label_counts, all_labels_combined, output_dir: str, emotion_map: dict
):
    """Plot distributions per language and across all languages."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    label_to_name = {str(k): v.capitalize() for k, v in emotion_map.items()}

    for lang, splits in label_counts.items():
        total_counts = splits["all"]
        if not total_counts:
            continue

        renamed_counts = {
            label_to_name.get(lbl): count for lbl, count in total_counts.items()
        }
        labels, values = zip(*sorted(renamed_counts.items(), key=lambda x: x[0]))

        plt.figure(figsize=(9, 4))
        plt.bar(labels, values, color="seagreen")
        plt.title(f"Label distribution ({lang.upper()})")
        plt.xlabel("Emotion")
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / f"{lang}_label_distribution.png")
        plt.close()

    if all_labels_combined:
        renamed_all = {
            label_to_name.get(lbl, lbl): count
            for lbl, count in all_labels_combined.items()
        }
        labels, values = zip(*sorted(renamed_all.items(), key=lambda x: x[0]))

        plt.figure(figsize=(9, 4))
        plt.bar(labels, values, color="darkorange")
        plt.title("Label distribution across all languages")
        plt.xlabel("Emotion")
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / "all_languages_distribution.png")
        plt.close()


if __name__ == "__main__":
    cfg = load_config()
    emotion_map = cfg.dataset.emotion_map
    label_counts, all_labels = load_label_counts("dataset/clean")
    plot_distribution(label_counts, all_labels, "plots/label_distribution", emotion_map)
