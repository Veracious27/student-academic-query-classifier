
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
data = pd.read_csv("data/student_queries_clean.csv")

# Calculate query lengths
data["query_length"] = data["query"].apply(
    lambda text: len(text.split())
)

# General statistics
print("DATASET OVERVIEW")
print("-------------------------")
print("Total queries:", len(data))
print("Total categories:", data["category"].nunique())

print("\nQUERY LENGTH STATISTICS")
print("-------------------------")
print(data["query_length"].describe())

# Average query length by category
print("\nAVERAGE QUERY LENGTH BY CATEGORY")
print("-------------------------")
print(
    data.groupby("category")["query_length"]
    .mean()
    .round(2)
)

# Display shortest and longest queries
print("\nSHORTEST QUERY")
print(data.loc[data["query_length"].idxmin(), "query"])

print("\nLONGEST QUERY")
print(data.loc[data["query_length"].idxmax(), "query"])

# Plot query length distribution
plt.figure(figsize=(10, 5))
plt.hist(data["query_length"], bins=20, edgecolor="black")
plt.title("Distribution of Student Query Lengths")
plt.xlabel("Number of Words")
plt.ylabel("Number of Queries")
plt.tight_layout()
plt.savefig("data/query_length_distribution.png")
plt.show()

print("\nChart saved in the data folder.")
