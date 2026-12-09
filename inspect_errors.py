
import pandas as pd

# Load model predictions
results = pd.read_csv("data/test_predictions.csv")

# Identify incorrect predictions
errors = results[
    results["actual_category"] != results["predicted_category"]
]

print("TEST ERROR ANALYSIS")
print("===================")

print("Total test queries:", len(results))
print("Correct predictions:", len(results) - len(errors))
print("Incorrect predictions:", len(errors))

print("\nINCORRECTLY CLASSIFIED QUERIES:")

if len(errors) > 0:
    for _, row in errors.iterrows():
        print("\nQuery:", row["query"])
        print("Actual category:", row["actual_category"])
        print("Predicted category:", row["predicted_category"])
else:
    print("No incorrect predictions found.")


# Display confusion matrix
print("\nCONFUSION MATRIX:")

matrix = pd.read_csv("data/confusion_matrix.csv", index_col=0)
print(matrix)
