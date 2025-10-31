import csv
import logging
import random
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.utils.load_config import load_config


def preprocess_tsv(cfg, input_file: str, output_dir: str) -> None:
    """
    Clean and split a single TSV dataset file into train/validation/test sets.

    The input TSV file must contain two columns:
    - column 0: text
    - column 1: comma-separated label IDs

    This function:
      1. Removes malformed, empty, duplicate, or invalid rows.
      2. Filters texts longer than 1000 characters.
      3. Ensures label IDs are within [1, 9].
      4. Stratifies and splits the dataset into train/val/test.
      5. Writes cleaned splits to separate TSV files in the output directory.

    Args:
        cfg (dict[str, Any]):
            Configuration dictionary, typically loaded from a YAML file.
            Expected keys:
            - cfg["dataset"]["split"]["val"]
            - cfg["dataset"]["split"]["test"]
            - cfg["seed"]
        input_file (str):
            Path to the raw TSV input file.
        output_dir (str):
            Directory where cleaned train/val/test TSV files will be saved.

    Returns:
        None

    Raises:
        FileNotFoundError: If `input_file` does not exist.
        KeyError: If required keys are missing from `cfg`.
        ValueError: If no valid rows remain after cleaning.
    """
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
    logging.info(f"Total cleaned rows: {total}")

    labels_only = [label.split(",")[0].strip() for _, label in cleaned_rows]

    train_rows, temp_rows, y_train, y_temp = train_test_split(
        cleaned_rows,
        labels_only,
        test_size=cfg["dataset"]["split"]["val"] + cfg["dataset"]["split"]["test"],
        random_state=cfg["seed"],
        stratify=labels_only,
    )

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

    for name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        split_path = output_dir / f"{name}.tsv"
        with open(split_path, "w", encoding="utf-8", newline="") as outfile:
            writer = csv.writer(outfile, delimiter="\t")
            writer.writerows(rows)
        logging.info(f"Saved {len(rows)} rows → {split_path}")

    logging.info(f"Preprocessing and split complete for {input_file.stem}.")
    logging.info("-" * 40)


def preprocess_data(cfg, data_dir: str, output_dir: str) -> None:
    """
    Batch preprocess all TSV files in a directory.

    Iterates over all `.tsv` files in `data_dir`, cleans and splits each one
    using `preprocess_tsv`, and saves the results into per-language subfolders.

    Args:
        cfg (dict[str, Any]):
            Global configuration dictionary.
        data_dir (str):
            Directory containing raw TSV files.
        output_dir (str):
            Directory to store cleaned train/val/test splits.

    Returns:
        None
    """
    input_dir = Path(data_dir)
    output_dir = Path(output_dir)
    for tsv_file in input_dir.glob("*.tsv"):
        lang_output_dir = Path(output_dir) / tsv_file.stem
        preprocess_tsv(cfg, tsv_file, lang_output_dir)


if __name__ == "__main__":
    cfg = load_config()
    preprocess_data(cfg, "dataset/raw", "dataset/clean")
