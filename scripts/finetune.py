import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.runner import run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["gemma", "umt5"],
        help="Backbone identifier to fine-tune.",
    )
    parser.add_argument(
        "--peft",
        type=str,
        default="lora",
        choices=["lora", "dora"],
        help="Adapter type to apply (LoRA or DoRA).",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="multi",
        choices=["multi", "en", "es", "fr", "de", "fi"],
        help="Language subset to use for training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_training(
        model_key=args.model,
        adapter_type=args.peft,
        language=args.language,
        config_path=Path("config.yaml"),
        output_root=Path("results"),
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
