import csv
from torch.utils.data import Dataset
from typing import Dict, List, Callable
import random


class SingleLanguageDataset(Dataset):
    """Loads and processes a single-language TSV file."""
    def __init__(self, path: str, lang: str, emotion_map: Dict[int, str]):
        self.lang = lang
        self.data = []

        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for row in reader:
                if not row: continue
                text, numeric_labels_str = row[0].strip(), row[1].strip()
                
                text_labels = [
                    emotion_map[int(l.strip())] 
                    for l in numeric_labels_str.split(",")
                ]

                self.data.append({
                    "input": text,
                    "labels": ", ".join(text_labels),
                    "lang": lang
                })


    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        return self.data[idx]


class MultiLanguageDataset(Dataset):
    """Aggregates multiple SingleLanguageDataset objects."""
    def __init__(self, lang_paths: Dict[str, str], emotion_map: Dict[int, str])
        self.langs = list(lang_paths.keys())
        self.num_langs = len(lang_paths)
        self.data = [SingleLanguageDataset(path, lang, emotion_map).data for lang, path in lang_path.items()]


    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict:
        return self.data[idx]
