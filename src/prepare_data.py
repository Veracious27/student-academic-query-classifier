
import pandas as pd
import re
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Load original dataset
data = pd.read_csv("data/student_queries.csv")

# 2. Clean missing values
data = data.dropna(subset=["query", "category"]).copy()

data["query"] = data["query"].astype(str).str.strip()
data["category"] = data["category"].astype(str).str.strip()

# 3. Remove accidental headers and empty queries
data = data[
    (data["query"] != "") &
    (data["category"] != "") &
    (data["query"].str.lower() != "query") &
    (data["category"].str.lower() != "category")
].copy()

# 4. Normalize queries for duplicate detection
def normalize_query(text):
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

data["normalized_query"] = data["query"].apply(
    normalize_query
)

# 5. Remove duplicate normalized queries
data = data.drop_duplicates(
    subset=["normalized_query"],
    keep="first"
).copy()

data = data.drop(columns=["normalized_query"])

# 6. Check category distribution
print("\nCLEANED DATASET")
print(data["category"].value_counts())

# 7. Split: 70% training, 15% validation, 15% testing
X = data["query"]
y = data["category"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# 8. Save datasets
Path("data").mkdir(exist_ok=True)

pd.DataFrame({
    "query": X_train,
    "category": y_train
}).to_csv("data/train.csv", index=False)

pd.DataFrame({
    "query": X_val,
    "category": y_val
}).to_csv("data/validation.csv", index=False)

pd.DataFrame({
    "query": X_test,
    "category": y_test
}).to_csv("data/test.csv", index=False)

# 9. Display results
print("\nDATASET PREPARATION COMPLETED")
print("Total records:", len(data))
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

print("\nDATASETS SAVED SUCCESSFULLY")
