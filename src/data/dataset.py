import csv
import random
from typing import Dict, Literal

import pandas as pd
from torch.utils.data import Dataset


class SingleLanguageDataset(Dataset):
    """Loads a single-language TSV dataset of format: <text>\t<labels>"""

    def __init__(
        self,
        path: str,
        lang: str,
        emotion_map: Dict[int, str],
        model_type: Literal["gemma", "UMT5"] = None,
        instructions: Dict[str, str] = None,
    ):
        self.lang = lang
        self.model_type = model_type
        self.instructions = instructions

        df = pd.read_csv(
            path, sep="\t", header=None, names=["text", "labels"], quoting=3
        )
        df = df.dropna(subset=["text", "labels"])

        if model_type == "gemma":
            self.data = {"prompt": [], "completion": []}
            instruction = self.instructions.get(lang, "en")
            for _, row in df.iterrows():
                text = str(row["text"]).strip().replace("\t", " ").replace("\n", " ")
                label_ids = [
                    int(x) for x in str(row["labels"]).split(",") if x.strip().isdigit()
                ]
                label_names = [emotion_map[i] for i in label_ids if i in emotion_map]
                label_str = ", ".join(label_names)

                user_content = f"{instruction}\nSentence: {text}"

                self.data["prompt"].append(user_content)
                self.data["completion"].append(label_str)

        elif model_type == "UMT5":
            self.data = []
            instruction = self.instructions.get(lang, "en")
            for _, row in df.iterrows():
                text = str(row["text"]).strip().replace("\t", " ").replace("\n", " ")
                label_ids = [
                    int(x) for x in str(row["labels"]).split(",") if x.strip().isdigit()
                ]
                label_names = [emotion_map[i] for i in label_ids if i in emotion_map]
                label_str = ", ".join(label_names)
                self.data.append(
                    {"input": f"{instruction} {text}", "labels": label_str}
                )
        else:
            for _, row in df.iterrows():
                text = str(row["text"]).strip().replace("\t", " ").replace("\n", " ")
                label_ids = [
                    int(x) for x in str(row["labels"]).split(",") if x.strip().isdigit()
                ]
                label_names = [emotion_map[i] for i in label_ids if i in emotion_map]
                label_str = ", ".join(label_names)
                self.data.append((f"{text}", label_str))

    def __getitem__(self, idx):
        return (
            {k: v[idx] for k, v in self.data.items()}
            if isinstance(self.data, dict)
            else self.data[idx]
        )

    def __len__(self):
        return (
            len(self.data["prompt"]) if isinstance(self.data, dict) else len(self.data)
        )


class MultiLanguageDataset(Dataset):
    """Aggregates multiple SingleLanguageDataset objects into one."""

    def __init__(
        self,
        lang_paths: Dict[str, str],
        emotion_map: Dict[int, str],
        model_type: str,
        instructions: Dict[str, str],
        seed: int = 42,
    ):
        self.langs = list(lang_paths.keys())
        rng = random.Random(seed)

        if model_type == "gemma":
            self.data = {"prompt": [], "completion": []}
            for lang, path in lang_paths.items():
                ds = SingleLanguageDataset(
                    path, lang, emotion_map, model_type, instructions
                )
                self.data["prompt"].extend(ds.data["prompt"])
                self.data["completion"].extend(ds.data["completion"])
            combined = list(zip(self.data["prompt"], self.data["completion"]))
            rng.shuffle(combined)
            self.data["prompt"], self.data["completion"] = zip(*combined)

        elif model_type == "UMT5":
            self.data = []
            for lang, path in lang_paths.items():
                ds = SingleLanguageDataset(
                    path, lang, emotion_map, model_type, instructions
                )
                self.data.extend(ds.data)
            rng.shuffle(self.data)

    def __getitem__(self, idx):
        return (
            {k: v[idx] for k, v in self.data.items()}
            if isinstance(self.data, dict)
            else self.data[idx]
        )

    def __len__(self):
        return (
            len(self.data["prompt"]) if isinstance(self.data, dict) else len(self.data)
        )
