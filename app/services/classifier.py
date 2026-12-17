import torch
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
)

from app.core.config import settings


class ComplexityClassifier:
    def __init__(self):
        print(f"Loading trained classifier from {settings.MODEL_PATH} ...")
        self.tokenizer = DistilBertTokenizer.from_pretrained(settings.MODEL_PATH)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            settings.MODEL_PATH
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def predict(self, query: str) -> int:
        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        return int(torch.argmax(logits, dim=1).item())