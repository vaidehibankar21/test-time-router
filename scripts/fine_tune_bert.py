import json
import numpy as np

from sklearn.model_selection import train_test_split

from transformers import (DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
)

from datasets import Dataset

print("Loading dataset...")
with open("data/processed/complexity_dataset.json", "r")as f:
    data = json.load(f)

texts = [item["query"] for item in data]
scores = [item["complexity_score"] for item in data]

def score_to_label(score):
    if score<= 3:
        return 0
    elif score <=7:
        return 1
    else:
        return 2

labels = [score_to_label(s) for s in scores]

print(f"Total samples: {len(texts)}")
print(f"Class distribution: Simple = {labels.count(0)}, Medium = {labels.count(1)}, Complex = {labels.count(2)}")

train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

print("Loading Tokenizer...")
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_function(texts):
    return tokenizer(texts, padding = "max_length", truncation=True, max_length=128)

train_encodings = tokenize_function(train_texts)
val_encodings = tokenize_function(val_texts)

train_dataset = Dataset.from_dict({
    "input_ids" : train_encodings["input_ids"],
    "attention_mask" : train_encodings["attention_mask"],
    "labels" : train_labels
})

val_dataset = Dataset.from_dict({
    "input_ids" : val_encodings["input_ids"],
    "attention_mask": val_encodings["attention_mask"],
    "labels" : val_labels
})

print("Loading DistilBert model...")
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels = 3)

training_args = TrainingArguments(
    output_dir = "./models/classifier",
    num_train_epochs = 5,
    per_device_train_batch_size = 16,
    per_device_eval_batch_size = 16,
    warmup_steps = 100,
    weight_decay = 0.01,
    logging_steps = 10,
    eval_strategy = "epoch",
    save_strategy = "epoch",
    load_best_model_at_end = True,
    metric_for_best_model = "accuracy",
    report_to = "none"
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis  = 1)
    return {"accuracy": (predictions == labels).astype(np.float32).mean().item()}

trainer = Trainer(
    model = model,
    args = training_args,
    train_dataset = train_dataset,
    eval_dataset = val_dataset,
    compute_metrics = compute_metrics
)

print("Training started...")
trainer.train()

print("Saving final model...")
model.save_pretrained("./models/classifier/final")
tokenizer.save_pretrained("./models/classifier/final")
print("Phase 4 completed. Model saved.")