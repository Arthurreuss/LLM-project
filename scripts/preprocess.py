import csv
import logging
import random
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.utils.load_config import load_config, logging_config


def preprocess_tsv(input_file: str, output_dir: str):
    cfg = load_config()
    input_file = Path(input_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"Loading from {input_file}")
    seen = set()
    cleaned_rows = []

    with open(input_file, "r", encoding="utf-8") as infile:
        reader = csv.reader(infile, delimiter="\t")
        for row in reader:
            if len(row) < 2:
                logging.info(f"Skipping malformed row: {row}")
                continue
            text, label = row[0].strip(), row[1].strip()
            if ".xml" in text or ".xml" in label:
                logging.info("Skipping .xml line")
                continue
            if len(text) == 0 or len(label) == 0:
                logging.info("Skipping empty text or label")
                continue
            if len(text) > 1000:
                logging.info("Skipping overly long text")
                continue
            labels = [int(l.strip()) for l in label.split(",")]
            if any(l < 1 or l > 9 for l in labels):
                logging.info(f"Skipping invalid labels in line: {row}")
                continue
            key = (text, label)
            if key in seen:
                logging.info("Skipping duplicate line")
                continue
            seen.add(key)
            cleaned_rows.append((text, label))

    total = len(cleaned_rows)
    if total == 0:
        logging.error("No valid rows found — nothing to split.")
        return
    logging.info(f"Total cleaned rows: {total}")

    # --- Stratified split logic using sklearn ---
    labels_only = [
        row[1] for row in cleaned_rows
    ]  # label strings as stratification target

    try:
        # first split → train (70%) and temp (30%)
        train_rows, temp_rows, y_train, y_temp = train_test_split(
            cleaned_rows,
            labels_only,
            test_size=cfg["dataset"]["split"]["val"] + cfg["dataset"]["split"]["test"],
            random_state=cfg["seed"],
            stratify=labels_only,
        )

        # second split → val (20%) and test (10%)
        val_ratio = cfg["dataset"]["split"]["val"] / (
            cfg["dataset"]["split"]["val"] + cfg["dataset"]["split"]["test"]
        )

        val_rows, test_rows, y_val, y_test = train_test_split(
            temp_rows,
            y_temp,
            test_size=(1 - val_ratio),
            random_state=cfg["seed"],
            stratify=y_temp,
        )

    except ValueError as e:
        # fallback if stratification fails (e.g. too few samples per class)
        logging.warning(f"Stratified split failed: {e}. Falling back to random split.")
        random.seed(cfg["seed"])
        random.shuffle(cleaned_rows)
        n_train = int(total * cfg["dataset"]["split"]["train"])
        n_val = int(total * cfg["dataset"]["split"]["val"])
        n_test = total - n_train - n_val
        train_rows = cleaned_rows[:n_train]
        val_rows = cleaned_rows[n_train : n_train + n_val]
        test_rows = cleaned_rows[n_train + n_val :]

    # --- Write out splits ---
    for name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        split_path = output_dir / f"{name}.tsv"
        with open(split_path, "w", encoding="utf-8", newline="") as outfile:
            writer = csv.writer(outfile, delimiter="\t")
            writer.writerows(rows)
        logging.info(f"Saved {len(rows)} rows → {split_path}")

    logging.info(f"Preprocessing and split complete for {input_file.stem}.")
    logging.info("-" * 40)


def preprocess_data(data_dir: str, output_dir: str):
    input_dir = Path(data_dir)
    output_dir = Path(output_dir)
    for tsv_file in input_dir.glob("*.tsv"):
        lang_output_dir = Path(output_dir) / tsv_file.stem
        preprocess_tsv(tsv_file, lang_output_dir)


if __name__ == "__main__":
    load_config()
    preprocess_data("dataset/raw", "dataset/clean")
