# Fake News Detection

An NLP project to detect **fake vs real news articles** using classical ML baselines and a fine-tuned DistilBERT model.

**Owner:** Akash Adhikary

---

## Overview

This project uses TF-IDF with multiple classifiers as baselines, then compares against a fine-tuned DistilBERT transformer on the ISOT Fake & Real News dataset.

**Dataset:** [ISOT Fake & Real News — Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

---

## Project Structure

```
├── Fake_News_Detection.ipynb   # Main notebook
└── README.md
```

---

## Pipeline

1. Setup & Imports
2. Load Dataset
3. EDA — Class Balance, Subjects, Article Length, Dates
4. Multivariate Analysis
5. Word-level Analysis & Word Clouds
6. Text Cleaning
7. TF-IDF + Logistic Regression (baseline)
8. TF-IDF + Linear SVM
9. TF-IDF + Random Forest
10. DistilBERT Fine-tuning (small subset)
11. Comparative Evaluation

---

## Tech Stack

`Transformers (HuggingFace)` · `PyTorch` · `scikit-learn` · `NLTK` · `WordCloud` · `Plotly`

---

## How to Run

1. Open the notebook in [Google Colab](https://colab.research.google.com/)
2. Run all cells sequentially
3. A Kaggle account is required for dataset download via `kagglehub`
