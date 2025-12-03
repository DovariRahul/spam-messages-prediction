import re
import string

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# -------- 1. Load dataset --------
# Replace 'spam.csv' with your actual dataset path
DATA_PATH = "spam.csv"

df = pd.read_csv(DATA_PATH)

# If your file has different column names, adjust here:
# Example for Kaggle SMS Spam Collection:
# df = df.rename(columns={'v1': 'label', 'v2': 'message'})
# df = df[['label', 'message']]

# Keep only needed columns (adjust if necessary)
df = df[['Category', 'Message']]

# Drop missing values
df.dropna(subset=['Category', 'Message'], inplace=True)

# -------- 2. Basic text cleaning function --------
def clean_text(text):
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r'http\S+|www.\S+', ' url ', text)
    # Remove numbers
    text = re.sub(r'\d+', ' number ', text)
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['cleaned_message'] = df['Message'].apply(clean_text)

X = df['cleaned_message']
y = df['Category']

# -------- 3. Train/test split --------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------- 4. Build pipeline (vectorizer + classifier) --------
# TfidfVectorizer handles tokenization and stopword removal.
# MultinomialNB supports predict_proba for confidence scores.
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",  # stopword removal
        ngram_range=(1, 2),    # unigrams + bigrams
        max_df=0.95,
        min_df=2
    )),
    ("clf", MultinomialNB())
])

# -------- 5. Train model --------
pipeline.fit(X_train, y_train)

# -------- 6. Evaluate model --------
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)  # for confidence scores

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label='spam')
recall = recall_score(y_test, y_pred, pos_label='spam')
f1 = f1_score(y_test, y_pred, pos_label='spam')

print("=== Evaluation Metrics ===")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}\n")

print("=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))

# -------- 7. Save trained pipeline --------
# This pipeline includes both preprocessing and model.
MODEL_PATH = "spam_classifier.pkl"
joblib.dump(pipeline, MODEL_PATH)

print(f"\nModel saved to {MODEL_PATH}")
