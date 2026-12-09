
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load trained model
model_path = "models/distilbert"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

categories = np.load(
    f"{model_path}/label_classes.npy",
    allow_pickle=True
)

# Prediction function
def classify_query(query):
    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)
    predicted_class = torch.argmax(probabilities, dim=1).item()

    category = categories[predicted_class]
    confidence = probabilities[0][predicted_class].item()

    return category, confidence


# Interactive testing
print("\nSTUDENT ACADEMIC QUERY CLASSIFIER")
print("Type 'exit' to stop.")

while True:
    query = input("\nEnter a student query: ")

    if query.lower() == "exit":
        break

    category, confidence = classify_query(query)

    print("\nPredicted category:", category)
    print("Confidence:", f"{confidence:.2%}")
