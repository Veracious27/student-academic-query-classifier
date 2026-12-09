
import pandas as pd

# Load the student queries dataset
df = pd.read_csv("data/student_queries.csv")

# Display the first five records
print("\n--- FIRST FIVE STUDENT QUERIES ---")
print(df.head())

# Display dataset information
print("\n--- DATASET INFORMATION ---")
print(df.info())

# Count total queries
print("\n--- TOTAL QUERIES ---")
print(len(df))

# Count queries in each category
print("\n--- CATEGORY DISTRIBUTION ---")
print(df["category"].value_counts())

# Check for missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Check for duplicate queries
print("\n--- DUPLICATE QUERIES ---")
print(df["query"].duplicated().sum())
