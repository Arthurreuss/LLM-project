#!/usr/bin/env python3
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load_label_counts(data_dir: str):
    data_dir = Path(data_dir)
    # Structure: {lang: {split: Counter}}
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
            split_name = split_file.replace(".tsv", "")

            with open(tsv_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f, delimiter="\t")
                for row in reader:
                    if len(row) < 2:
                        continue
                    label_str = row[1]
                    labels = [
                        l.strip()
                        for l in label_str.replace(";", ",").split(",")
                        if l.strip()
                    ]
                    label_counts[lang][split_name].update(labels)
                    all_labels_combined.update(labels)
    return label_counts, all_labels_combined


def plot_distribution(label_counts, all_labels_combined, output_dir: str):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1️⃣ Per-split plots per language
    for lang, splits in label_counts.items():
        for split_name, counts in splits.items():
            plt.figure(figsize=(8, 4))
            labels, values = zip(*sorted(counts.items())) if counts else ([], [])
            plt.bar(labels, values, color="steelblue")
            plt.title(f"{lang.upper()} - {split_name} split label distribution")
            plt.ylabel("Count")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(output_dir / f"{lang}_{split_name}_distribution.png")
            plt.close()

    # 2️⃣ Combined (all splits) per language
    for lang, splits in label_counts.items():
        total_counts = Counter()
        for split_counts in splits.values():
            total_counts.update(split_counts)

        plt.figure(figsize=(8, 4))
        labels, values = (
            zip(*sorted(total_counts.items())) if total_counts else ([], [])
        )
        plt.bar(labels, values, color="seagreen")
        plt.title(f"{lang.upper()} - all splits combined")
        plt.ylabel("Count")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / f"{lang}_all_splits_distribution.png")
        plt.close()

    # 3️⃣ Combined across all languages
    plt.figure(figsize=(8, 4))
    labels, values = (
        zip(*sorted(all_labels_combined.items())) if all_labels_combined else ([], [])
    )
    plt.bar(labels, values, color="darkorange")
    plt.title("Label distribution across all languages")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "all_languages_distribution.png")
    plt.close()


def main():

    label_counts, all_labels = load_label_counts("dataset/clean")
    plot_distribution(label_counts, all_labels, "plots/label_distribution")


if __name__ == "__main__":
    main()
