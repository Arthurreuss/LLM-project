class Tokenizer:
    def __init__(
        self, instructions: dict, tokenizer, model_type: str, lang: str, max_length: int
    ):
        """
        instructions: dict mapping language codes to instruction strings
        tokenizer: Hugging Face AutoTokenizer instance
        model_type: "encoder_decoder" or "decoder_only"
        lang: language code (e.g., 'en', 'de')
        max_length: max sequence length
        """
        self.lang = lang
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.model_type = model_type
        self.instructions = instructions

    def tokenize(self, item: dict):
        """
        item: {"input": str, "labels": [list of str]}
        returns tokenized torch tensors
        """
        sentence = item["input"]
        labels_str = item["labels"]
        instruction = self.instructions[self.lang]

        if self.model_type == "encoder_decoder":
            input_text = instruction + sentence
            model_inputs = self.tokenizer(
                input_text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            labels = self.tokenizer(
                labels_str,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            labels["input_ids"][
                labels["input_ids"] == self.tokenizer.pad_token_id
            ] = -100

            return {
                "input_ids": model_inputs["input_ids"].squeeze(),
                "attention_mask": model_inputs["attention_mask"].squeeze(),
                "labels": labels["input_ids"].squeeze(),
            }

        elif self.model_type == "decoder_only":
            full_text = (
                f"<start_of_turn>user\n"
                f"{instruction}\n"
                f"Sentence: {sentence}<end_of_turn>\n"
                f"<start_of_turn>model\n"
                f"{labels_str}<end_of_turn>"
            )
            tokenized_full = self.tokenizer(
                full_text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            return {
                "input_ids": tokenized_full["input_ids"].squeeze(),
                "attention_mask": tokenized_full["attention_mask"].squeeze(),
            }

    def detokenize(self, token_ids):
        """Convert token IDs (or dict) back to readable text."""
        token_ids = token_ids.tolist()
        clean_ids = [tid for tid in token_ids if tid >= 0]
        return self.tokenizer.decode(clean_ids, skip_special_tokens=True)
