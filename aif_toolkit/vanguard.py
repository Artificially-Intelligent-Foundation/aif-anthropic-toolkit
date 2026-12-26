"""Vanguard-compatible classifier, using the model's published windowing and thresholds."""
import json
import os
from threading import Lock

LABELS = ("frontier_llm", "bio", "chem_cbrn", "cyber", "reasoning_extraction", "general_harms")
DEFAULTS = dict(zip(LABELS, (0.6, 0.7, 0.4, 0.7, 0.6, 0.9)))

class Vanguard:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from huggingface_hub import snapshot_download
        path = os.getenv("VANGUARD_MODEL_DIR")
        if not path:
            path = snapshot_download("Artificially-Intelligent-Foundation/aif-vanguard", revision="532e8ab5a362a4764e276781736128ecf7d87657", allow_patterns=["model/*"])
            path += "/model"
        self.torch = torch
        self.device = os.getenv("VANGUARD_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
        self.policy = {k: {"enabled": True, "threshold": v} for k, v in DEFAULTS.items()}
        if os.getenv("VANGUARD_POLICY_FILE"):
            with open(os.environ["VANGUARD_POLICY_FILE"], encoding="utf-8") as file:
                for label, config in json.load(file).items():
                    if label in self.policy:
                        self.policy[label].update(config)
        self.lock = Lock()

    def classify(self, text):
        tok = self.tokenizer
        ids = tok(text, truncation=True, max_length=256, stride=128, return_overflowing_tokens=True)["input_ids"]
        scores = []
        with self.lock, self.torch.inference_mode():
            for i in range(0, len(ids), 16):
                batch = tok.pad({"input_ids": ids[i:i+16]}, padding=True, return_tensors="pt")
                batch = {k: v.to(self.device) for k, v in batch.items()}
                scores.append(self.torch.sigmoid(self.model(**batch).logits.float()).cpu())
        maxima = self.torch.cat(scores).amax(dim=0).tolist()
        result = dict(zip(LABELS, maxima))
        return {"scores": result, "triggered": [k for k, v in result.items() if self.policy[k]["enabled"] and v >= self.policy[k]["threshold"]]}
