import csv
import logging

from torch.utils.data import Dataset

from src.utils.load_config import load_config


class SingleLanguageDataset(Dataset):
    def __init__(self, path, lang, processor):
        """
        path: path to clean TSV file
        lang: language code (e.g., 'en', 'de')
        processor: callable, e.g. EncoderDecoderProcessor
        """
        self.cfg = load_config()
        self.lang = lang
        self.data = []
        self.processor = processor
        self.emotion_map = self.cfg["dataset"]["emotion_map"]

        with open(path, "r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for row in reader:
                text, label_str = row[0].strip(), row[1].strip()
                item = {"input": text, "labels": label_str}
                self.data.append(item)

        logging.info(
            f"Loaded {len(self.data)} clean samples for language '{lang}' from {path}"
        )

    def _convert_labels_to_text(self, label_str):
        """Convert comma-separated numeric labels to text."""
        labels = []
        for l in label_str.split(","):
            l_id = int(l.strip())
            labels.append(self.emotion_map[l_id])
        return labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        item["labels"] = self._convert_labels_to_text(item["labels"])
        return self.processor(item)


class MultiLanguageDataset(Dataset):
    def __init__(self, lang_paths: dict, processor):
        """
        lang_paths: dict like {'en': 'data/en/train.tsv', 'de': 'data/de/train.tsv'}
        processor: callable, e.g. EncoderDecoderProcessor
        """
        self.cfg = load_config()
        self.processor = processor
        self.data = []
        self.langs = list(lang_paths.keys())

        for lang, path in lang_paths.items():
            logging.info(f"Loading dataset for language '{lang}' from {path}")
            subset = SingleLanguageDataset(path=path, lang=lang, processor=processor)
            # attach lang info per sample
            for item in subset.data:
                item["lang"] = lang
            self.data.extend(subset.data)

        logging.info(
            f"Loaded total of {len(self.data)} samples across {len(self.langs)} languages."
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        # ensure labels are converted and processed
        item["labels"] = SingleLanguageDataset._convert_labels_to_text(
            self, item["labels"]
        )
        return self.processor(item)
