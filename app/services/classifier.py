from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

import torch

from app.core.config import settings

class ComplexityClassifier:
    def __init__(self):
        print("Loading trained classifier...")
        self.tokenizer = DistilBertTokenizer.from_pretrained(settings.MODEL_PATH)
        self.model = DistilBertForSequenceClassification.from_pretrained(settings.MODEL_PATH)

        self.model.eval()

    def predict(self, query: str) -> int:
        inputs = self.tokenizer(query, return_tensors="pt", truncation=True, max_length = 128)

        with torch.no_grad():
            outputs = self.model(**inputs)

            class_id = torch.argmax(outputs.logits, dim=1).item()
            return class_id