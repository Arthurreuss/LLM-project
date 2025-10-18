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
        if self.model_type == "encoder_decoder":
            return self._process_encoder_decoder(batch)
        elif self.model_type == "decoder_only":
            return self._process_decoder_only(batch)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def _process_encoder_decoder(self, batch: Dict[str, List]) -> Dict[str, List[int]]:
        """Tokenizes for models like UMT5 using language-specific instructions."""
        input_texts = []
        for lang, sentence in zip(batch["lang"], batch["input"]):
            instruction = self.instructions.get(lang)
            input_texts.append(instruction + sentence)
        
        model_inputs = self.tokenizer(
            input_texts,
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

    def _process_decoder_only(self, batch: Dict[str, List]) -> Dict[str, List[int]]:
            """
            Tokenizes for models like Gemma, correctly masking the user prompt in the labels.
            """
            full_texts = []
            user_prompts = []

            for lang, sentence, label_str in zip(batch["lang"], batch["input"], batch["labels"]):
                instruction = self.instructions.get(lang, self.instructions['en'])
                user_content = f"{instruction}\nSentence: {sentence}"
                
                messages = [
                    {"role": "user", "content": user_content},
                    {"role": "model", "content": label_str}
                ]
                
                user_messages = [
                    {"role": "user", "content": user_content},
                    {"role": "model", "content": ""}
                ]
                
                user_prompt_text = self.tokenizer.apply_chat_template(
                    user_messages, 
                    tokenize=False, 
                    add_generation_prompt=True
                )
                user_prompts.append(user_prompt_text)

                formatted_text = self.tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=False 
                )
                full_texts.append(formatted_text)

            model_inputs = self.tokenizer(
                full_texts, 
                max_length=self.max_length + 32, 
                padding="max_length", 
                truncation=True
            )

            labels = np.array(model_inputs["input_ids"])

            
            user_prompt_tokenized = self.tokenizer(
                user_prompts,
                max_length=None, 
                truncation=False, 
                padding=False 
            )
            
            labels_max_len = labels.shape[1]
            prompt_lengths = [min(len(p), labels_max_len) for p in user_prompt_tokenized["input_ids"]]

            for i in range(len(labels)):
                labels[i, :prompt_lengths[i]] = -100

            model_inputs["labels"] = labels.tolist()
            return model_inputs
