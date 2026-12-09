
import os
import random
import json
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

from torch.optim import AdamW


# ============================================
# 1. CONFIGURATION
# ============================================

MODEL_NAME = "distilbert/distilbert-base-uncased"

MAX_LENGTH = 128
BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
RANDOM_SEED = 42

MODEL_DIR = "models/distilbert"
HISTORY_FILE = "training_history.csv"

os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================
# 2. REPRODUCIBILITY AND DEVICE
# ============================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 50)
print("DISTILBERT STUDENT QUERY CLASSIFICATION")
print("=" * 50)

print("Training device:", device)
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)


# ============================================
# 3. LOAD DATASETS
# ============================================

print("\nLOADING DATASETS...")

train_data = pd.read_csv("data/train.csv")
val_data = pd.read_csv("data/validation.csv")

required_columns = {"query", "category"}

for name, dataframe in [
    ("Training", train_data),
    ("Validation", val_data)
]:
    if not required_columns.issubset(dataframe.columns):
        raise ValueError(
            f"{name} dataset must contain query and category columns."
        )

    dataframe.dropna(
        subset=["query", "category"],
        inplace=True
    )

    dataframe["query"] = dataframe["query"].astype(str).str.strip()
    dataframe["category"] = dataframe["category"].astype(str).str.strip()

    dataframe.drop(
        dataframe[dataframe["query"] == ""].index,
        inplace=True
    )

categories = sorted(train_data["category"].unique())

if len(categories) != 7:
    raise ValueError(
        f"Expected 7 categories, but found {len(categories)}: {categories}"
    )

if set(categories) != set(val_data["category"].unique()):
    raise ValueError(
        "Training and validation categories do not match!"
    )

label2id = {
    label: index
    for index, label in enumerate(categories)
}

id2label = {
    index: label
    for label, index in label2id.items()
}

print("\nCATEGORIES:")
for index, category in id2label.items():
    print(f"{index}: {category}")

print("\nTRAINING RECORDS:", len(train_data))
print("VALIDATION RECORDS:", len(val_data))


# ============================================
# 4. LOAD TOKENIZER
# ============================================

print("\nLOADING DISTILBERT TOKENIZER...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# ============================================
# 5. PYTORCH DATASET
# ============================================

class StudentQueryDataset(Dataset):

    def __init__(self, dataframe):

        self.queries = dataframe["query"].tolist()

        self.labels = [
            label2id[label]
            for label in dataframe["category"]
        ]

    def __len__(self):

        return len(self.queries)

    def __getitem__(self, index):

        encoding = tokenizer(
            self.queries[index],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


train_dataset = StudentQueryDataset(train_data)
val_dataset = StudentQueryDataset(val_data)


# ============================================
# 6. DATA LOADERS
# ============================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================
# 7. LOAD DISTILBERT CLASSIFICATION MODEL
# ============================================

print("\nLOADING DISTILBERT CLASSIFICATION MODEL...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(categories),
    id2label=id2label,
    label2id=label2id
)

model.to(device)


# ============================================
# 8. OPTIMIZER AND LEARNING RATE SCHEDULER
# ============================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

total_training_steps = len(train_loader) * EPOCHS

warmup_steps = int(0.1 * total_training_steps)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_training_steps
)


# ============================================
# 9. VALIDATION FUNCTION
# ============================================

def evaluate_model():

    model.eval()

    predictions = []
    actual_labels = []

    with torch.no_grad():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            predicted = torch.argmax(
                outputs.logits,
                dim=1
            )

            predictions.extend(
                predicted.cpu().numpy()
            )

            actual_labels.extend(
                labels.cpu().numpy()
            )

    accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    macro_f1 = f1_score(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    precision = precision_score(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "precision": precision,
        "recall": recall
    }


# ============================================
# 10. TRAINING FUNCTION
# ============================================

def train_one_epoch():

    model.train()

    total_loss = 0.0

    for batch in train_loader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        loss.backward()

        # Prevent excessively large gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    return average_loss


# ============================================
# 11. TRAINING LOOP
# ============================================

best_f1 = -1.0

training_history = []

best_model_saved = False

print("\nSTARTING DISTILBERT TRAINING")
print("=" * 50)

for epoch in range(EPOCHS):

    print(f"\nEPOCH {epoch + 1}/{EPOCHS}")
    print("-" * 40)

    training_loss = train_one_epoch()

    metrics = evaluate_model()

    print(f"Training Loss:       {training_loss:.4f}")
    print(f"Validation Accuracy: {metrics['accuracy']:.4f}")
    print(f"Validation Precision:{metrics['precision']:.4f}")
    print(f"Validation Recall:   {metrics['recall']:.4f}")
    print(f"Validation Macro F1: {metrics['macro_f1']:.4f}")

    training_history.append({
        "epoch": epoch + 1,
        "training_loss": training_loss,
        "validation_accuracy": metrics["accuracy"],
        "validation_precision": metrics["precision"],
        "validation_recall": metrics["recall"],
        "validation_macro_f1": metrics["macro_f1"]
    })

    # Save the model with the best validation macro-F1
    if metrics["macro_f1"] > best_f1:

        best_f1 = metrics["macro_f1"]

        model.save_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)

        # Save label mappings
        with open(
            os.path.join(MODEL_DIR, "label_mapping.json"),
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                {
                    "label2id": label2id,
                    "id2label": {
                        str(key): value
                        for key, value in id2label.items()
                    }
                },
                file,
                indent=4
            )

        best_model_saved = True

        print("\nBEST MODEL SAVED SUCCESSFULLY!")


# ============================================
# 12. SAVE TRAINING HISTORY
# ============================================

history_df = pd.DataFrame(training_history)

history_df.to_csv(
    HISTORY_FILE,
    index=False
)


# ============================================
# 13. FINAL TRAINING SUMMARY
# ============================================

print("\n" + "=" * 50)
print("TRAINING COMPLETED")
print("=" * 50)

print("Best Validation Macro F1:", round(best_f1, 4))

print("Model saved in:", MODEL_DIR)

print("Training history saved in:", HISTORY_FILE)

if not best_model_saved:
    raise RuntimeError("No best model was saved.")

print("\nMODEL TRAINING FINISHED SUCCESSFULLY!")
