import csv
import random
from typing import Dict, Literal

from torch.utils.data import Dataset


class SingleLanguageDataset(Dataset):
    """Loads and processes a single-language TSV file."""

    def __init__(self, path: str, lang: str, emotion_map: Dict[int, str], model_type: Literal["gemma", "UMT5"], instructions: Dict[str, str]):
        self.lang = lang
        if model_type == "gemma":
            self.data = {"prompt": [], "completion": []}
        else:
            self.data = []
        self.model_type = model_type
        self.instructions = instructions

        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for row in reader:
                if not row:
                    continue
                text, numeric_labels_str = row[0].strip(), row[1].strip()

                text_labels = ", ".join([
                    emotion_map[int(l.strip())] for l in numeric_labels_str.split(",")
                ])


                if model_type == "gemma":    
                    instruction = self.instructions.get(lang, self.instructions.get('en', ''))
                    user_content = f"{instruction}\nSentence: {text}"
                    
                    self.data["prompt"].append([
                        {"role": "user", "content": user_content}
                    ])
                    self.data["completion"].append([
                        {"role": "assistant", "content": text_labels}
                    ])

                else:
                    instruction = self.instructions.get(lang)
                    self.data.append(
                        {
                            "input": instruction + text,
                            "labels": text_labels
                        }
                    )
    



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


#class SingleLanguageDataset(Dataset):
#    """Loads and processes a single-language TSV file."""
#
#    def __init__(self, path: str, lang: str, emotion_map: Dict[int, str], model_type: Literal["gemma", "UMT5"], instructions: Dict[str, str]):
#        self.lang = lang
#        if model_type == "gemma":
#            self.data = {"prompt": [], "completion": []}
#        else:
#            self.data = []
#        self.model_type = model_type
#        self.instructions = instructions
#
#        with open(path, "r", encoding="utf-8") as f:
#            reader = csv.reader(f, delimiter="\t")
#            for row in reader:
#                if not row:
#                    continue
#                text, numeric_labels_str = row[0].strip(), row[1].strip()
#
#                text_labels = ", ".join([
#                    emotion_map[int(l.strip())] for l in numeric_labels_str.split(",")
#                ])
#
#
#                if model_type == "gemma":    
#                    instruction = self.instructions.get(lang, self.instructions.get('en', ''))
#                    user_content = f"{instruction}\nSentence: {text}"
#                    
#                    self.data["prompt"].append([
#                        {"role": "user", "content": user_content}
#                    ])
#                    self.data["completion"].append([
#                        {"role": "assistant", "content": text_labels}
#                    ])
#
#                else:
#                    instruction = self.instructions.get(lang)
#                    self.data.append(
#                        {
#                            "input": instruction + text,
#                            "labels": text_labels
#                        }
#                    )
#
#
#    def __len__(self) -> int:
#        if self.model_type == "gemma":
#            return len(self.data["prompt"])
#        return len(self.data)
#
#    def __getitem__(self, idx: int) -> Dict:
#        return self.data[idx]
#
#
#class MultiLanguageDataset(Dataset):
#    """Aggregates multiple SingleLanguageDataset objects."""
#
#    def __init__(
#        self, lang_paths: Dict[str, str], emotion_map: Dict[int, str], seed: int = 42
#    ):
#        self.data = []
#        self.langs = list(lang_paths.keys())
#
#        for lang, path in lang_paths.items():
#            lang_dataset = SingleLanguageDataset(path, lang, emotion_map)
#            self.data.extend(lang_dataset.data)
#
#        random.Random(seed).shuffle(self.data)
#
#    def __len__(self) -> int:
#        return len(self.data)
#
#    def __getitem__(self, idx: int) -> Dict:
#        return self.data[idx]
