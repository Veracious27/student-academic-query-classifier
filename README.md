
# Tripple Intel
### Intelligence Behind Every Query.

## Project Overview

Tripple Intel is an AI-powered student academic query classification system developed to help categorize student queries into relevant university service areas.

The system uses a fine-tuned DistilBERT model to analyse the text of a student's query and predict its most relevant category.

## Project Objectives

- Automate the classification of student queries.
- Improve the organization of student enquiries.
- Identify the appropriate university service area for each query.
- Demonstrate the application of Natural Language Processing and Artificial Intelligence in higher education.

## Query Categories

Tripple Intel classifies queries into seven categories:

1. Academic Support
2. Accommodation
3. Admissions
4. Examinations
5. Fees
6. ICT Support
7. Registration

## Technologies Used

- Python
- Streamlit
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Pandas
- Scikit-learn
- SQLite

## Project Structure

```text
student-academic-query-classifier/
├── app.py
├── database.py
├── requirements.txt
├── data/
├── models/
│   └── distilbert/
├── src/
├── evaluation_results/
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd student-academic-query-classifier
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

## Model Information

Tripple Intel uses a fine-tuned DistilBERT model for text classification.

The trained model weights and training checkpoints are not included in this Git repository because of their file sizes. They must be made available separately for the application to run.

## Project Contributors

- Dr. Fortine Mata
- Mr. Boniface Mwangi
- Ms. Veronica Muola

## Acknowledgements

This project was developed as part of the Africa AI Programme – Upskilling Programme capstone project at the University of Embu.

## Project Status

Developed as an academic capstone project.
