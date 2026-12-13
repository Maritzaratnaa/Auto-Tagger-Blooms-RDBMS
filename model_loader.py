from __future__ import annotations

import re
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

class BloomTagger:
    """Load the published classifier once and reuse it for each request."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = self._labels(self.model.config.id2label, self.model.config.num_labels)
        self.stop_words: set[str] | None = None
        self.ready = True

    @staticmethod
    def _labels(config_labels: dict[Any, str] | None, count: int) -> list[str]:
        config_labels = config_labels or {}
        labels = [str(config_labels.get(index, config_labels.get(str(index), f"C{index + 1}"))) for index in range(count)]
        if all(label.lower().startswith("label_") for label in labels):
            labels = [f"C{index + 1}" for index in range(count)]
        return labels

    def _load_stop_words(self) -> set[str]:
        if self.stop_words is None:
            try:
                import nltk
                from nltk.corpus import stopwords

                try:
                    words = stopwords.words("indonesian")
                except LookupError:
                    nltk.download("stopwords", quiet=True)
                    words = stopwords.words("indonesian")
                self.stop_words = set(words)
            except LookupError:
                # Keep inference available in offline deployments where the NLTK corpus was not bundled.
                self.stop_words = set()
        return self.stop_words

    def _preprocess(self, text: str) -> str:
        lowered = text.lower()
        words = re.sub(r"[^\w\s]", " ", lowered, flags=re.UNICODE).split()
        stop_words = self._load_stop_words()
        return " ".join(word for word in words if word not in stop_words)

    @torch.inference_mode()
    def predict(self, questions: list[str]) -> list[dict[str, Any]]:
        encoded = self.tokenizer(
            [self._preprocess(question) for question in questions],
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt",
        )
        encoded = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        probabilities = torch.softmax(self.model(**encoded).logits, dim=-1)
        scores, indices = probabilities.max(dim=-1)
        return [
            {"label": self.id2label[int(index)], "confidence": round(float(score) * 100, 2)}
            for score, index in zip(scores.cpu(), indices.cpu())
        ]
