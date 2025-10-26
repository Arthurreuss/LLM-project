import re
import string
from typing import Dict, Iterable, List

import numpy as np
import torch
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import EvalPrediction, PreTrainedTokenizerBase


def build_metrics_fn(
    tokenizer: PreTrainedTokenizerBase,
    emotion_labels: Iterable[str],
    decode_batch_size: int = 64,
):
    label_list = [label.lower() for label in emotion_labels]
    pattern = re.compile(r"\b(" + "|".join(re.escape(label) for label in label_list) + r")\b")
    label_set = {label.lower() for label in label_list}
    mlb = MultiLabelBinarizer(classes=label_list)
    mlb.fit([label_list])
    pad_token_id = tokenizer.pad_token_id or 0
    num_labels = len(label_list)

    state: Dict[str, np.ndarray | int] = {}

    def reset_state() -> None:
        state["tp"] = np.zeros(num_labels, dtype=np.int64)
        state["fp"] = np.zeros(num_labels, dtype=np.int64)
        state["fn"] = np.zeros(num_labels, dtype=np.int64)
        state["support"] = np.zeros(num_labels, dtype=np.int64)
        state["intersection"] = 0
        state["union"] = 0
        state["hamming_mismatch"] = 0
        state["hamming_total"] = 0

    reset_state()

    def decode(batch: np.ndarray) -> List[str]:
        texts: List[str] = []
        for start in range(0, len(batch), decode_batch_size):
            chunk = batch[start : start + decode_batch_size]
            texts.extend(
                tokenizer.batch_decode(chunk, skip_special_tokens=True)
            )
        return texts

    template_markers = [
        "\nassistant\n",
        "\nmodel\n",
        "<start_of_turn>assistant",
        "<start_of_turn>model",
        "assistant:",
        "model:",
        "assistant\n",
        "model\n",
    ]

    punctuation_table = str.maketrans("", "", string.punctuation)

    def extract_completion(text: str) -> str:
        if not text:
            return ""
        sanitized = text.replace("\r", "\n")
        lowered = sanitized.lower()
        for marker in template_markers:
            marker_lower = marker.lower()
            idx = lowered.rfind(marker_lower)
            if idx != -1:
                start = idx + len(marker)
                sanitized = sanitized[start:]
                lowered = lowered[start:]
                break
        sanitized = re.sub(r"<\|.*?\|>", " ", sanitized)
        sanitized = re.sub(r"<.*?>", " ", sanitized)
        return sanitized.strip()

    def to_label_list(text_series: List[str]) -> List[List[str]]:
        result: List[List[str]] = []
        for raw_text in text_series:
            completion = extract_completion(raw_text)
            normalized = completion.translate(punctuation_table)
            candidates = re.split(r"[,\n]+", normalized)
            labels = [
                token.strip().lower()
                for token in candidates
                if token.strip().lower() in label_set
            ]
            result.append(labels)
        return result

    def parse_targets(series: List[str]) -> List[List[str]]:
        return to_label_list(series)

    def parse_predictions(series: List[str]) -> List[List[str]]:
        parsed = []
        for text in series:
            completion = extract_completion(text)
            matches = pattern.findall(completion.lower())
            if matches:
                parsed.append(matches)
            else:
                normalized = completion.translate(punctuation_table).lower()
                candidates = re.split(r"[,\n]+", normalized)
                labels = [
                    token.strip()
                    for token in candidates
                    if token.strip() in label_set
                ]
                parsed.append(labels)
        return parsed

    def prepare(eval_pred: EvalPrediction) -> tuple[np.ndarray, np.ndarray]:
        predictions = eval_pred.predictions[0] if isinstance(
            eval_pred.predictions, tuple
        ) else eval_pred.predictions
        labels_array = eval_pred.label_ids

        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu()
        if isinstance(labels_array, torch.Tensor):
            labels_array = labels_array.detach().cpu()

        predictions = np.asarray(predictions)
        labels_np = np.asarray(labels_array)

        if predictions.ndim == 3:
            predictions = predictions.argmax(axis=-1)

        predictions[predictions == -100] = pad_token_id
        labels_np[labels_np == -100] = pad_token_id

        decoded_predictions = decode(predictions)
        decoded_labels = decode(labels_np)
        print(f"\n Decoded predictions: {decoded_predictions}")
        print(f"\n Decoded labels: {decoded_labels}")

        parsed_pred = parse_predictions(decoded_predictions)
        parsed_true = parse_targets(decoded_labels)

        y_pred = mlb.transform(parsed_pred)
        y_true = mlb.transform(parsed_true)
        return y_true.astype(np.int64), y_pred.astype(np.int64)

    def update_state(y_true: np.ndarray, y_pred: np.ndarray) -> None:
        true_bool = y_true.astype(bool)
        pred_bool = y_pred.astype(bool)

        tp = np.logical_and(true_bool, pred_bool).sum(axis=0)
        fp = np.logical_and(~true_bool, pred_bool).sum(axis=0)
        fn = np.logical_and(true_bool, ~pred_bool).sum(axis=0)

        state["tp"] += tp
        state["fp"] += fp
        state["fn"] += fn
        state["support"] += true_bool.sum(axis=0)
        state["intersection"] += int(tp.sum())
        state["union"] += int(np.logical_or(true_bool, pred_bool).sum())
        state["hamming_mismatch"] += int((true_bool != pred_bool).sum())
        state["hamming_total"] += int(true_bool.size)

    def finalize() -> Dict[str, float]:
        tp = state["tp"].astype(float)
        fp = state["fp"].astype(float)
        fn = state["fn"].astype(float)

        precision_per_label = np.divide(
            tp,
            tp + fp,
            out=np.zeros_like(tp),
            where=(tp + fp) > 0,
        )
        recall_per_label = np.divide(
            tp,
            tp + fn,
            out=np.zeros_like(tp),
            where=(tp + fn) > 0,
        )
        f1_per_label = np.divide(
            2 * precision_per_label * recall_per_label,
            precision_per_label + recall_per_label,
            out=np.zeros_like(tp),
            where=(precision_per_label + recall_per_label) > 0,
        )

        precision_macro = precision_per_label.mean()
        recall_macro = recall_per_label.mean()
        macro_f1 = f1_per_label.mean()

        tp_micro = tp.sum()
        fp_micro = fp.sum()
        fn_micro = fn.sum()

        precision_micro = tp_micro / (tp_micro + fp_micro) if (tp_micro + fp_micro) > 0 else 0.0
        recall_micro = tp_micro / (tp_micro + fn_micro) if (tp_micro + fn_micro) > 0 else 0.0
        micro_f1 = (
            2 * precision_micro * recall_micro / (precision_micro + recall_micro)
            if (precision_micro + recall_micro) > 0
            else 0.0
        )

        intersection = state["intersection"]
        union = state["union"]
        jaccard = intersection / union if union > 0 else 0.0

        hamming_total = state["hamming_total"]
        hamming = state["hamming_mismatch"] / hamming_total if hamming_total > 0 else 0.0

        results = {
            "micro_f1": float(micro_f1),
            "macro_f1": float(macro_f1),
            "jaccard_index": float(jaccard),
            "hamming_loss": float(hamming),
            "precision_micro": float(precision_micro),
            "recall_micro": float(recall_micro),
            "precision_macro": float(precision_macro),
            "recall_macro": float(recall_macro),
        }

        for idx, label in enumerate(label_list):
            results[f"f1_{label}"] = float(f1_per_label[idx])
            results[f"precision_{label}"] = float(precision_per_label[idx])
            results[f"recall_{label}"] = float(recall_per_label[idx])

        return results

    def compute(eval_pred: EvalPrediction | None, compute_result: bool | None = None) -> Dict[str, float]:
        if compute_result:
            metrics = finalize()
            reset_state()
            return metrics

        if eval_pred is None:
            return {}

        y_true, y_pred = prepare(eval_pred)
        update_state(y_true, y_pred)

        if compute_result is None:
            metrics = finalize()
            reset_state()
            return metrics
        print(f"Eval state: {state}")

        return {}

    return compute
