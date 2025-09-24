# src/train.py

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import os

# ------------------------------
# Load data
# ------------------------------
train_df = pd.read_csv("data/sentiment/train.csv")
dev_df = pd.read_csv("data/sentiment/dev.csv")
test_df = pd.read_csv("data/sentiment/test.csv")

# ------------------------------
# Baseline pipeline: TF-IDF + Logistic Regression
# ------------------------------
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1,2), max_features=20000)),
    ("clf", LogisticRegression(max_iter=200, class_weight="balanced"))
])

# ------------------------------
# Train
# ------------------------------
pipeline.fit(train_df["text"], train_df["label"])

# ------------------------------
# Evaluate on Dev Set
# ------------------------------
dev_preds = pipeline.predict(dev_df["text"])
print("Dev set performance:")
print(classification_report(dev_df["label"], dev_preds))

# ------------------------------
# Predict on Test Set
# ------------------------------
test_preds = pipeline.predict(test_df["text"])

# ------------------------------
# Save predictions to CSV
# ------------------------------
os.makedirs("submissions", exist_ok=True)
output_df = pd.DataFrame({
    "text": test_df["text"],
    "label": test_preds
})
output_df.to_csv("submissions/sentiment_test_predictions.csv", index=False)

print("✅ Sentiment predictions saved to submissions/sentiment_test_predictions.csv")
