from src.utils.load_config import load_config


class EncoderDecoderProcessor:
    def __init__(self, tokenizer, lang, max_length):
        self.cfg = load_config()
        self.lang = lang
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instructions = self.cfg["dataset"]["instructions"]

    def __call__(self, item):
        sentence = item["input"]
        labels_str = ", ".join(item["labels"])

        instruction = self.instructions[self.lang]
        input_text = instruction + sentence

        model_inputs = self.tokenizer(
            input_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                labels_str,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

        labels["input_ids"][labels["input_ids"] == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": model_inputs["input_ids"].squeeze(),
            "attention_mask": model_inputs["attention_mask"].squeeze(),
            "labels": labels["input_ids"].squeeze(),
        }


class DecoderOnlyProcessor:
    def __init__(self, tokenizer, lang, max_length):
        self.cfg = load_config()
        self.lang = lang
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instructions = self.cfg["dataset"]["instructions"]

    def __call__(self, item):
        sentence = item["input"]
        labels_str = ", ".join(item["labels"])

        full_text = (
            f"<start_of_turn>user\n"
            f"{self.instructions[self.lang]}\n"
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

        # Note: For true SFT, the labels should be a copy of input_ids with prompt tokens masked.
        # The SFTTrainer handles this automatically. If using a custom training loop,
        # a DataCollatorForCompletionOnlyLM is the best way to handle this masking.
        return {
            "input_ids": tokenized_full["input_ids"].squeeze(),
            "attention_mask": tokenized_full["attention_mask"].squeeze(),
        }
