import json
import os
import sys

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
    Trainer,
    TrainingArguments,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_PATH = "data/processed/complexity_dataset.json"
OUT_DIR = "./models/classifier/final"

print("Loading dataset...")
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

texts = [item["query"] for item in data]
scores = [item["complexity_score"] for item in data]


def score_to_label(score):
    if score <= 3:
        return 0
    elif score <= 7:
        return 1
    return 2


labels = [score_to_label(s) for s in scores]

print(f"Total samples: {len(texts)}")
print(
    f"Class distribution: "
    f"Simple={labels.count(0)}, "
    f"Medium={labels.count(1)}, "
    f"Complex={labels.count(2)}"
)

train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,  # important
)

print("Loading tokenizer...")
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")


def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )


train_ds = Dataset.from_dict({"text": train_texts, "labels": train_labels}).map(
    tokenize, batched=True
)
val_ds = Dataset.from_dict({"text": val_texts, "labels": val_labels}).map(
    tokenize, batched=True
)

train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

print("Loading DistilBERT...")
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=3
)

training_args = TrainingArguments(
    output_dir="./models/classifier",
    num_train_epochs=5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    warmup_steps=100,
    weight_decay=0.01,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",
)


def compute_metrics(eval_pred):
    logits, labels_arr = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels_arr, preds)}


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
)

print("Training started...")
trainer.train()

print("Validation report:")
preds = np.argmax(trainer.predict(val_ds).predictions, axis=1)
print(classification_report(val_labels, preds, digits=3, zero_division=0))

print("Saving final model...")
model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print(f"Done. Model saved to {OUT_DIR}")