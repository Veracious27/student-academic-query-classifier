
import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================
# 1. CONFIGURATION
# ============================================

MODEL_DIR = "models/distilbert"
TEST_FILE = "data/test.csv"

MAX_LENGTH = 128
BATCH_SIZE = 4

OUTPUT_DIR = "evaluation_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 55)
print("DISTILBERT FINAL MODEL EVALUATION")
print("=" * 55)

print("Evaluation device:", device)


# ============================================
# 2. LOAD TEST DATA
# ============================================

print("\nLOADING TEST DATASET...")

test_data = pd.read_csv(TEST_FILE)

test_data = test_data.dropna(
    subset=["query", "category"]
).copy()

test_data["query"] = test_data["query"].astype(str).str.strip()
test_data["category"] = test_data["category"].astype(str).str.strip()

test_data = test_data[test_data["query"] != ""].copy()

print("Test records:", len(test_data))


# ============================================
# 3. LOAD LABEL MAPPINGS
# ============================================

with open(
    os.path.join(MODEL_DIR, "label_mapping.json"),
    "r",
    encoding="utf-8"
) as file:

    label_mapping = json.load(file)

label2id = label_mapping["label2id"]

id2label = {
    int(key): value
    for key, value in label_mapping["id2label"].items()
}

categories = [
    id2label[index]
    for index in sorted(id2label)
]

if set(test_data["category"].unique()) != set(categories):
    raise ValueError(
        "Test dataset categories do not match saved model categories."
    )

print("\nCATEGORIES:")
for category in categories:
    print("-", category)


# ============================================
# 4. LOAD TRAINED MODEL AND TOKENIZER
# ============================================

print("\nLOADING TRAINED MODEL...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.to(device)
model.eval()

print("Trained model loaded successfully!")


# ============================================
# 5. PREPARE TEST DATASET
# ============================================

class TestQueryDataset(Dataset):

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


test_dataset = TestQueryDataset(test_data)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================
# 6. MAKE PREDICTIONS
# ============================================

print("\nGENERATING TEST PREDICTIONS...")

predictions = []
actual_labels = []
confidence_scores = []

with torch.no_grad():

    for batch in test_loader:

        input_ids = batch["input_ids"].to(device)

        attention_mask = batch["attention_mask"].to(device)

        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        predicted = torch.argmax(
            probabilities,
            dim=1
        )

        confidence = torch.max(
            probabilities,
            dim=1
        ).values

        predictions.extend(
            predicted.cpu().numpy()
        )

        actual_labels.extend(
            labels.cpu().numpy()
        )

        confidence_scores.extend(
            confidence.cpu().numpy()
        )


# ============================================
# 7. CALCULATE EVALUATION METRICS
# ============================================

accuracy = accuracy_score(
    actual_labels,
    predictions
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

macro_f1 = f1_score(
    actual_labels,
    predictions,
    average="macro",
    zero_division=0
)


# ============================================
# 8. DISPLAY RESULTS
# ============================================

print("\n" + "=" * 55)
print("FINAL TEST RESULTS")
print("=" * 55)

print(f"Test Accuracy:  {accuracy:.4f}")
print(f"Macro Precision:{precision:.4f}")
print(f"Macro Recall:   {recall:.4f}")
print(f"Macro F1 Score: {macro_f1:.4f}")

print("\nCLASSIFICATION REPORT")
print("-" * 55)

report = classification_report(
    actual_labels,
    predictions,
    labels=list(range(len(categories))),
    target_names=categories,
    zero_division=0
)

print(report)

with open(
    os.path.join(OUTPUT_DIR, "classification_report.txt"),
    "w",
    encoding="utf-8"
) as file:

    file.write(report)


# ============================================
# 9. SAVE METRICS
# ============================================

metrics = {
    "accuracy": accuracy,
    "precision_macro": precision,
    "recall_macro": recall,
    "f1_macro": macro_f1
}

pd.DataFrame([metrics]).to_csv(
    os.path.join(OUTPUT_DIR, "test_metrics.csv"),
    index=False
)


# ============================================
# 10. CONFUSION MATRIX
# ============================================

cm = confusion_matrix(
    actual_labels,
    predictions,
    labels=list(range(len(categories)))
)

plt.figure(figsize=(11, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=categories,
    yticklabels=categories
)

plt.title("DistilBERT Test Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=300
)

plt.close()


# ============================================
# 11. SAVE INDIVIDUAL PREDICTIONS
# ============================================

results = test_data.copy()

results["actual_category"] = [
    id2label[int(label)]
    for label in actual_labels
]

results["predicted_category"] = [
    id2label[int(label)]
    for label in predictions
]

results["confidence"] = confidence_scores

results["correct_prediction"] = (
    results["actual_category"]
    == results["predicted_category"]
)

results.to_csv(
    os.path.join(OUTPUT_DIR, "test_predictions.csv"),
    index=False
)


# ============================================
# 12. FINAL SUMMARY
# ============================================

print("\n" + "=" * 55)
print("EVALUATION COMPLETED SUCCESSFULLY")
print("=" * 55)

print("Test records:", len(test_data))
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1: {macro_f1:.4f}")

print("\nEvaluation files saved in:", OUTPUT_DIR)

print("\nFiles generated:")
print("- test_metrics.csv")
print("- classification_report.txt")
print("- confusion_matrix.png")
print("- test_predictions.csv")

print("\nFINAL MODEL EVALUATION FINISHED!")
