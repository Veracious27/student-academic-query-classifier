
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from datasets import Dataset

# 1. Load training and validation data
train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/validation.csv")

# 2. Encode category labels
label_encoder = LabelEncoder()
train_df["label"] = label_encoder.fit_transform(train_df["category"])
val_df["label"] = label_encoder.transform(val_df["category"])

# 3. Load DistilBERT
model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=len(label_encoder.classes_),
    id2label={
        i: label for i, label in enumerate(label_encoder.classes_)
    },
    label2id={
        label: i for i, label in enumerate(label_encoder.classes_)
    }
)

# 4. Convert data into Hugging Face datasets
train_dataset = Dataset.from_pandas(
    train_df[["query", "label"]]
)

val_dataset = Dataset.from_pandas(
    val_df[["query", "label"]]
)

# 5. Tokenize the text
def tokenize_function(examples):
    return tokenizer(
        examples["query"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

train_dataset = train_dataset.map(tokenize_function, batched=True)
val_dataset = val_dataset.map(tokenize_function, batched=True)

train_dataset = train_dataset.rename_column("label", "labels")
val_dataset = val_dataset.rename_column("label", "labels")

train_dataset.set_format(
    "torch",
    columns=["input_ids", "attention_mask", "labels"]
)

val_dataset.set_format(
    "torch",
    columns=["input_ids", "attention_mask", "labels"]
)

# 6. Define evaluation metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "macro_f1": f1
    }

# 7. Configure training
training_args = TrainingArguments(
    output_dir="models/distilbert/checkpoints",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    weight_decay=0.01,
    report_to="none"
)

# 8. Train the model
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

trainer.train()

# 9. Save model and tokenizer
Path("models/distilbert").mkdir(parents=True, exist_ok=True)

trainer.save_model("models/distilbert")
tokenizer.save_pretrained("models/distilbert")

np.save(
    "models/distilbert/label_classes.npy",
    label_encoder.classes_
)

print("\nDistilBERT training completed!")
print("Model saved in models/distilbert/")
