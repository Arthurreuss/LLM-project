from huggingface_hub import snapshot_download

from scripts.finetune import finetune
from scripts.load_raw_data import download_file
from scripts.preprocess import preprocess_data
from scripts.prompting import promting_baseline
from src.utils.load_config import load_config


def main():
    # download_raw_data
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

    # preprocess_data
    cfg = load_config()
    preprocess_data(cfg, "dataset/raw", "dataset/clean")

    # download_pretrained_models
    snapshot_download(repo_id="google/gemma-3-4b-it")
    snapshot_download(repo_id="google/umt5-xl")

    # finetune and evaluate model with PEFT
    model = "gemma"  # or "UMT5"
    peft_type = "lora"  # or "dora"
    lang = "de"  # target language code, e.g., "de", "en", "es", "fi", "fr", "multi"
    finetune(model, peft_type, lang)

    # prompting baseline evaluation
    promting_baseline()


if __name__ == "__main__":
    main()
