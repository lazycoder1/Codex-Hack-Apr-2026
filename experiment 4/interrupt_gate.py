from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class InterruptGateDecision:
    probability: float
    triggered: bool


class InterruptGate:
    def __init__(
        self,
        *,
        model_dir: Path,
        threshold: float,
        max_length: int,
        requested_device: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.threshold = threshold
        self.max_length = max_length
        self._torch = torch
        self._lock = threading.Lock()
        self.device = self._resolve_device(requested_device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

    def _resolve_device(self, requested_device: str) -> str:
        if requested_device and requested_device != "auto":
            return requested_device
        if self._torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def score(self, text: str) -> float:
        clean = text.strip()
        if not clean:
            return 0.0
        with self._lock:
            encoded = self.tokenizer(
                clean,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self._torch.no_grad():
                logits = self.model(**encoded).logits
                probs = self._torch.softmax(logits, dim=-1)[0]
            return float(probs[1].item())

    def decide(self, text: str) -> InterruptGateDecision:
        probability = self.score(text)
        return InterruptGateDecision(
            probability=probability,
            triggered=probability >= self.threshold,
        )

