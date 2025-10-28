from typing import Dict, List, Tuple, Union

from transformers import PreTrainedTokenizer


class TokenizerProcessor:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        model_type: str,
        instructions: Dict[str, str],
        max_length: int,
    ):
        self.tokenizer = tokenizer
        self.model_type = model_type
        self.instructions = instructions
        self.max_length = max_length

    def __call__(self, batch: Dict[str, List]) -> Dict[str, List[int]]:
        if self.model_type == "encoder_decoder":
            return self._process_encoder_decoder(batch)
        elif self.model_type == "decoder_only":
            return self._process_decoder_only(batch)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def _process_encoder_decoder(self, batch: Dict[str, List]) -> Dict[str, List[int]]:
        model_inputs = self.tokenizer(
            batch["input"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
        )

        labels = self.tokenizer(
            batch["labels"],
            max_length=32,
            padding="max_length",
            truncation=True,
        )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    def _process_decoder_only(self, batch):
        combined_texts = [p + c for p, c in zip(batch["prompt"], batch["completion"])]
        tokenized = self.tokenizer(
            combined_texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
        )

        labels = []
        for p, c in zip(batch["prompt"], batch["completion"]):
            prompt_ids = self.tokenizer(p, max_length=self.max_length, truncation=True)[
                "input_ids"
            ]
            full_ids = self.tokenizer(
                p + c, max_length=self.max_length, truncation=True
            )["input_ids"]

            label_ids = full_ids.copy()

            label_ids[: len(prompt_ids)] = [-100] * len(prompt_ids)

            label_ids += [-100] * (self.max_length - len(label_ids))
            labels.append(label_ids[: self.max_length])

        tokenized["labels"] = labels
        return tokenized
