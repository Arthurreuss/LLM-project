#!/usr/bin/env python3
import logging
from pathlib import Path

import requests

from src.utils.load_config import logging_config


def download_file(url: str, output_dir: str):
    if "github.com" in url and "/blob/" in url:
        url = url.replace("github.com", "raw.githubusercontent.com").replace(
            "/blob/", "/"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = url.split("/")[-1]
    out_path = output_dir / filename

    logging.info(f"Downloading {url} → {out_path}")
    response = requests.get(url)
    response.raise_for_status()

    with open(out_path, "wb") as f:
        f.write(response.content)

    logging.info(f"Saved {out_path}")


if __name__ == "__main__":
    logging_config()

    output_dir = "dataset/raw"
    download_file(
        "https://github.com/Helsinki-NLP/XED/blob/master/Projections/de-projections.tsv",
        output_dir,
    )
    download_file(
        "https://github.com/Helsinki-NLP/XED/blob/master/Projections/en-projections.tsv",
        output_dir,
    )
    download_file(
        "https://github.com/Helsinki-NLP/XED/blob/master/Projections/es-projections.tsv",
        output_dir,
    )
    download_file(
        "https://github.com/Helsinki-NLP/XED/blob/master/Projections/fi-projections.tsv",
        output_dir,
    )
    download_file(
        "https://github.com/Helsinki-NLP/XED/blob/master/Projections/fr-projections.tsv",
        output_dir,
    )
