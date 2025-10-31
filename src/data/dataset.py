import csv
import random
from typing import Any, Dict, Literal

import pandas as pd
from torch.utils.data import Dataset


class SingleLanguageDataset(Dataset):
    """
    Loads a single-language emotion classification dataset from a TSV file.

    Depending on the model type, the dataset is prepared differently:
    - "gemma": stores data as a dict with keys "prompt" and "completion"
    - "UMT5": stores data as a list of dicts with keys "input" and "labels"

    Attributes:
        lang (str): Language identifier (e.g. "en", "de").
        model_type (Literal["gemma", "UMT5"] | None): Model type that determines output format.
        instructions (Dict[str, str]): Instruction prompts per language.
        data (Union[Dict[str, List[str]], List[Dict[str, str]], List[Tuple[str, str]]]):
            Container with the processed data ready for tokenization.
    """

    def __init__(
        self,
        path: str,
        lang: str,
        emotion_map: Dict[int, str],
        model_type: Literal["gemma", "UMT5"] = None,
        instructions: Dict[str, str] = None,
    ) -> None:
        """
        Initialize a dataset for a single language.

        Args:
            path: Path to the TSV dataset file.
            lang: Language code of the dataset.
            emotion_map: Maps integer label IDs to emotion strings.
            model_type: Model type ("gemma" or "UMT5"), controls output structure.
            instructions: Optional dictionary with per-language instruction prompts.
        """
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

    def __getitem__(self, idx: int) -> Any:
        """Return a single data item."""
        return (
            {k: v[idx] for k, v in self.data.items()}
            if isinstance(self.data, dict)
            else self.data[idx]
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return (
            len(self.data["prompt"]) if isinstance(self.data, dict) else len(self.data)
        )


class MultiLanguageDataset(Dataset):
    """
    Aggregates multiple SingleLanguageDataset objects into one combined dataset.
    Maintains structure consistency with SingleLanguageDataset:
    - For "gemma": keeps a dict with "prompt" and "completion"
    - For "UMT5": keeps a list of dicts
    """

    def __init__(
        self,
        lang_paths: Dict[str, str],
        emotion_map: Dict[int, str],
        model_type: str,
        instructions: Dict[str, str],
        seed: int = 42,
    ) -> None:
        """
        Initialize a multi-language dataset.

        Args:
            lang_paths: Mapping from language codes to TSV file paths.
            emotion_map: Maps label IDs to emotion strings.
            model_type: Model type determining data format ("gemma" or "UMT5").
            instructions: Dictionary with instruction prompts per language.
            seed: Random seed used for shuffling combined data.
        """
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

    def __getitem__(self, idx: int) -> Any:
        """Return one sample from the dataset."""
        return (
            {k: v[idx] for k, v in self.data.items()}
            if isinstance(self.data, dict)
            else self.data[idx]
        )

    def __len__(self) -> int:
        """Return the total number of samples."""
        return (
            len(self.data["prompt"]) if isinstance(self.data, dict) else len(self.data)
        )
