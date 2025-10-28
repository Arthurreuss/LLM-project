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
        self.data = []

        df = pd.read_csv(
            path, sep="\t", header=None, names=["text", "labels"], quoting=3
        )
        df = df.dropna(subset=["text", "labels"])

        if model_type == "gemma":
            instruction = self.instructions.get(lang, "en")
            for _, row in df.iterrows():
                text = str(row["text"]).strip().replace("\t", " ").replace("\n", " ")
                label_ids = [
                    int(x) for x in str(row["labels"]).split(",") if x.strip().isdigit()
                ]
                label_names = [emotion_map[i] for i in label_ids if i in emotion_map]
                label_str = ", ".join(label_names)

                self.data.append(
                    {
                        "prompt": (
                            "<start_of_turn>user\n"
                            f"{instruction}:\nSentence: {text}\n"
                            "<end_of_turn>\n"
                            "<start_of_turn>model\n"
                        ),
                        "completion": f"{label_str}\n<end_of_turn>",
                    }
                )

        elif model_type == "UMT5":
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
        return self.data[idx]

    def __len__(self):
        return len(self.data)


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
        self.data = []
        for lang, path in lang_paths.items():
            ds = SingleLanguageDataset(
                path, lang, emotion_map, model_type, instructions
            )
            self.data.extend(ds.data)
        rng.shuffle(self.data)
