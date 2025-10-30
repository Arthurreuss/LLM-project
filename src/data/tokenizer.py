from typing import Dict, List, Tuple, Union

import numpy as np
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

    def _process_decoder_only(
        self,
        batch: Dict[str, List],
    ) -> Dict[str, List[int]]:
        """
        Tokenizes data for decoder-only models (e.g., Gemma).
        - train: tokenizes prompt + completion, masks prompt tokens in labels.
        - eval/test: tokenizes full prompt + completion, keeps labels for metric comparison.
        """

        self.tokenizer.padding_side = "right"
        full_texts, user_prompts = [], []

        for idx, (user_content, label_str) in enumerate(
            zip(batch["prompt"], batch["completion"])
        ):
            # always create the user prompt text
            user_prompt_text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            user_prompts.append(user_prompt_text)

            # for both train and eval: include ground-truth assistant completion
            messages = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": label_str},
            ]
            formatted_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            full_texts.append(formatted_text)

        if not full_texts:
            raise ValueError("No text to tokenize. Check dataset content.")

        # tokenize
        model_inputs = self.tokenizer(
            full_texts,
            max_length=self.max_length + 32,
            padding="max_length",
            truncation=True,
        )

        labels = np.array(model_inputs["input_ids"], dtype=np.int64)

        # mask prompt tokens for all modes
        user_prompt_tokenized = self.tokenizer(
            user_prompts, truncation=False, padding=False
        )
        labels_max_len = labels.shape[1]
        prompt_lengths = [
            min(len(p), labels_max_len) for p in user_prompt_tokenized["input_ids"]
        ]

        for i in range(len(labels)):
            labels[i, : prompt_lengths[i]] = -100

        model_inputs["labels"] = labels.tolist()

        return model_inputs
