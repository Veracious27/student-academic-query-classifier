
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "models/distilbert"

# Load trained model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# New student queries
student_queries = [
    "How can I apply for university admission?",
    "I paid my fees but my balance has not changed.",
    "I cannot access my student portal.",
    "When will the semester examination timetable be available?",
    "How can I get a room in the university hostel?",
    "I need help choosing my units for next semester.",
    "How do I register for my courses?",
    "How do I get a certificate of completion before graduation?",
    "I forgot my portal password. Can you help?",
    "My exam results are missing. What should I do?"
]

# Tokenize queries
inputs = tokenizer(
    student_queries,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}

# Predict categories
with torch.no_grad():
    outputs = model(**inputs)
    probabilities = torch.softmax(outputs.logits, dim=1)

    predictions = torch.argmax(probabilities, dim=1)

# Display results
print("\nNEW STUDENT QUERY CLASSIFICATION")
print("================================")

for query, prediction, scores in zip(
    student_queries,
    predictions.cpu().tolist(),
    probabilities.cpu().tolist()
):
    category = model.config.id2label[prediction]
    confidence = scores[prediction] * 100

    print("\nStudent Query:", query)
    print("Predicted Category:", category)
    print(f"Model Confidence: {confidence:.2f}%")
