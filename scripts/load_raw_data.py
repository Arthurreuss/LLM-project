import logging
from pathlib import Path

import requests


def download_file(url: str, output_dir: str) -> Path:
    """
    Download a file from a given URL and save it to the specified directory.

    If the URL is a GitHub "blob" link, it is automatically converted to a
    raw content URL for direct download.

    Args:
        url (str):
            The URL of the file to download. Supports normal and GitHub blob URLs.
        output_dir (str):
            Directory where the downloaded file will be saved.
            The directory will be created if it does not exist.

    Returns:
        Path:
            The full path to the downloaded file.
    """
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
