
import pandas as pd

# Load the original dataset
data = pd.read_csv("data/student_queries.csv")

# Remove leading and trailing spaces
data["query"] = data["query"].astype(str).str.strip()
data["category"] = data["category"].astype(str).str.strip()

# Remove accidental repeated header rows
data = data[
    (data["query"].str.lower() != "query") &
    (data["category"].str.lower() != "category")
]

# Remove duplicate queries
data = data.drop_duplicates(subset=["query"], keep="first")

# Save the cleaned dataset separately
data.to_csv("data/student_queries_clean.csv", index=False)

# Display cleaning results
print("DATA CLEANING COMPLETED")

print("\nTOTAL CLEANED RECORDS:")
print(len(data))

print("\nCATEGORY DISTRIBUTION:")
print(data["category"].value_counts())

print("\nMISSING VALUES:")
print(data.isnull().sum())

print("\nREMAINING DUPLICATE QUERIES:")
print(data["query"].duplicated().sum())

print("\nCLEANED DATASET SAVED TO:")
print("data/student_queries_clean.csv")
