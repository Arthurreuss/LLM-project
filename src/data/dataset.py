import csv
import random
from typing import Dict, Literal

from torch.utils.data import Dataset


class SingleLanguageDataset(Dataset):
    """Loads and processes a single-language TSV file."""

    def __init__(
        self,
        path: str,
        lang: str,
        emotion_map: Dict[int, str],
        model_type: Literal["gemma", "UMT5"],
        instructions: Dict[str, str],
    ):
        self.lang = lang
        self.model_type = model_type
        self.instructions = instructions
        if model_type == "gemma":
            self.data = {"prompt": [], "completion": []}
        elif model_type == "UMT5":
            self.data = []

        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                text, numeric_labels_str = row[0].strip(), row[1].strip()

                text_labels = ", ".join(
                    [emotion_map[int(l.strip())] for l in numeric_labels_str.split(",")]
                )

                if model_type == "gemma":
                    instruction = self.instructions.get(lang, "en")
                    user_content = f"{instruction}\nSentence: {text}"

                    self.data["prompt"].append(
                        [{"role": "user", "content": user_content}]
                    )
                    self.data["completion"].append(
                        [{"role": "assistant", "content": text_labels}]
                    )

                elif model_type == "UMT5":
                    instruction = self.instructions.get(lang, "en")
                    self.data.append(
                        {"input": instruction + text, "labels": text_labels}
                    )


class MultiLanguageDataset(Dataset):
    """Aggregates multiple SingleLanguageDataset objects."""

    def __init__(
        self,
        lang_paths: Dict[str, str],
        emotion_map: Dict[int, str],
        model_type: str,
        instructions: Dict[str, str],
        seed: int = 42,
    ):
        self.langs = list(lang_paths.keys())
        if model_type == "gemma":
            self.data = {"prompt": [], "completion": []}
            for lang, path in lang_paths.items():
                lang_dataset = SingleLanguageDataset(
                    path, lang, emotion_map, model_type, instructions
                )
                self.data["prompt"].extend(lang_dataset.data["prompt"])
                self.data["completion"].extend(lang_dataset.data["completion"])
                combined_list = list(zip(self.data["prompt"], self.data["completion"]))
                random.shuffle(combined_list)
                prompts, completions = zip(*combined_list)
                self.data["prompt"] = list(prompts)
                self.data["completion"] = list(completions)

        elif model_type == "UMT5":
            self.data = []
            for lang, path in lang_paths.items():
                lang_dataset = SingleLanguageDataset(
                    path, lang, emotion_map, model_type, instructions
                )
                self.data.extend(lang_dataset.data)
                random.Random(seed).shuffle(self.data)
