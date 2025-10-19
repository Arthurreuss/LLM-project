from transformers import PreTrainedTokenizer
from typing import Dict, List
import numpy as np

class TokenizerProcessor:
    """
    """
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        model_type: str,
        instructions: Dict[str, str],
        max_length: int
    ):
        """
        Args:
            tokenizer: The Hugging Face tokenizer instance.
            model_type: Either "encoder_decoder" or "decoder_only".
            instructions: A dictionary mapping language codes (e.g., 'en') to instruction strings.
            max_length: The maximum sequence length for the input.
        """
        self.tokenizer = tokenizer
        self.model_type = model_type
        self.instructions = instructions
        self.max_length = max_length

    def __call__(self, batch: Dict[str, List]) -> Dict[str, List[int]]:
        """Processes a batch of data from the dataset."""
        if self.model_type == "decoder_only":
            return self._process_decoder_only(batch)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def _process_encoder_decoder(self, batch: Dict[str, List]) -> Dict[str, List[int]]:
        """Tokenizes for models like UMT5 using language-specific instructions."""

        model_inputs = self.tokenizer(
            batch["input"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True
        )

        labels = self.tokenizer(
                batch["labels"],
                max_length=32,
                padding="max_length",
                truncation=True
       )
        
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs


