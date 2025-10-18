import csv
import random
from typing import Dict

from torch.utils.data import Dataset


class SingleLanguageDataset(Dataset):
    """Loads and processes a single-language TSV file."""

    def __init__(self, path: str, lang: str, emotion_map: Dict[int, str]):
        self.lang = lang
        self.data = []

        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                text, numeric_labels_str = row[0].strip(), row[1].strip()

                text_labels = [
                    emotion_map[int(l.strip())] for l in numeric_labels_str.split(",")
                ]

                self.data.append(
                    {
                        "input": text,
                        "labels": ", ".join(text_labels),
                        "lang": lang
                    }
                )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        return self.data[idx]


class MultiLanguageDataset(Dataset):
    """Aggregates multiple SingleLanguageDataset objects."""

    def __init__(
        self, lang_paths: Dict[str, str], emotion_map: Dict[int, str], seed: int = 42
    ):
        self.data = []
        self.langs = list(lang_paths.keys())

        for lang, path in lang_paths.items():
            lang_dataset = SingleLanguageDataset(path, lang, emotion_map)
            self.data.extend(lang_dataset.data)

        random.Random(seed).shuffle(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        return self.data[idx]
