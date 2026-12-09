
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

# File paths
DATA_DIR = Path("data")
SOURCE = DATA_DIR / "student_queries_clean.csv"

# Load updated dataset
df = pd.read_csv(SOURCE)

# Basic cleaning
df["query"] = df["query"].astype(str).str.strip()
df["category"] = df["category"].astype(str).str.strip()
df = df.dropna(subset=["query", "category"])
df = df[df["query"] != ""]

# Remove exact duplicate queries
df = df.drop_duplicates(subset=["query"], keep="first")

# First split: 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["category"],
    random_state=42
)

# Second split: 15% validation, 15% testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["category"],
    random_state=42
)

# Save new datasets
train_df.to_csv(DATA_DIR / "train.csv", index=False)
val_df.to_csv(DATA_DIR / "validation.csv", index=False)
test_df.to_csv(DATA_DIR / "test.csv", index=False)

# Display results
print("DATASET SPLITTING COMPLETED")
print("--------------------------------")
print("Training records:", len(train_df))
print("Validation records:", len(val_df))
print("Testing records:", len(test_df))
print("Total records:", len(train_df) + len(val_df) + len(test_df))

print("\nCATEGORY DISTRIBUTION")
for name, split in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Testing", test_df)
]:
    print(f"\n{name}:")
    print(split["category"].value_counts().sort_index())
