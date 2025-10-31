from typing import Dict, List, Tuple, Union

import numpy as np
from transformers import PreTrainedTokenizer


class TokenizerProcessor:
    """
    A unified tokenizer wrapper for handling both encoder-decoder and decoder-only
    models (e.g., UMT5 vs. Gemma) in a consistent format suitable for training and evaluation.

    Depending on the model type, this class:
      - Formats and tokenizes input and label text
      - Masks prompt tokens appropriately for decoder-only models
      - Adds "labels" fields for supervised training

    Attributes:
        tokenizer (PreTrainedTokenizer):
            The tokenizer associated with the language model.
        model_type (str):
            Either "encoder_decoder" or "decoder_only".
        instructions (Dict[str, str]):
            Instruction templates per language (unused in processing but available).
        max_length (int):
            Maximum token length for input sequences.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        model_type: str,
        instructions: Dict[str, str],
        max_length: int,
    ) -> None:
        """
        Initialize the TokenizerProcessor.

        Args:
            tokenizer (PreTrainedTokenizer):
                The tokenizer instance for the model.
            model_type (str):
                Model architecture type, must be one of {"encoder_decoder", "decoder_only"}.
            instructions (Dict[str, str]):
                Optional instruction templates per language.
            max_length (int):
                Maximum sequence length for tokenization.
        """
        self.tokenizer = tokenizer
        self.model_type = model_type
        self.instructions = instructions
        self.max_length = max_length

    def __call__(self, batch: Dict[str, List]) -> Dict[str, List[int]]:
        """
        Process and tokenize a batch according to the model type.

        Args:
            batch (Dict[str, List[Any]]):
                A batch of input samples.

        Returns:
            Dict[str, List[int]]:
                Tokenized inputs containing `input_ids`, `attention_mask`, and `labels`.

        Raises:
            ValueError:
                If `model_type` is not recognized.
        """
        if self.model_type == "encoder_decoder":
            return self._process_encoder_decoder(batch)
        elif self.model_type == "decoder_only":
            return self._process_decoder_only(batch)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def _process_encoder_decoder(self, batch: Dict[str, List]) -> Dict[str, List[int]]:
        """
        Tokenize data for encoder-decoder models (e.g., UMT5).

        Produces model inputs for sequence-to-sequence learning,
        where the encoder consumes the input text and the decoder
        predicts the labels.

        Args:
            batch (Dict[str, List[str]]):
                Dictionary containing:
                - "input": list of input strings
                - "labels": list of target label strings

        Returns:
            Dict[str, List[int]]:
                Tokenized model inputs with "input_ids", "attention_mask", and "labels".
        """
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
        Tokenize data for decoder-only models (e.g., Gemma).

        This method constructs conversational prompts using the model’s chat template.
        It prepares full prompt+completion pairs for supervised fine-tuning.
        Prompt tokens are masked with `-100` in the `labels` tensor to exclude them from loss computation.

        Args:
            batch (Dict[str, List[str]]):
                Dictionary containing:
                - "prompt": list of user instructions or text prompts
                - "completion": list of expected assistant outputs or labels

        Returns:
            Dict[str, List[int]]:
                Tokenized model inputs including masked "labels".

        Raises:
            ValueError:
                If no valid text data is found in the batch.
        """
        self.tokenizer.padding_side = "right"
        full_texts, user_prompts = [], []

        for idx, (user_content, label_str) in enumerate(
            zip(batch["prompt"], batch["completion"])
        ):

            user_prompt_text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            user_prompts.append(user_prompt_text)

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

        model_inputs = self.tokenizer(
            full_texts,
            max_length=self.max_length + 32,
            padding="max_length",
            truncation=True,
        )

        labels = np.array(model_inputs["input_ids"], dtype=np.int64)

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
