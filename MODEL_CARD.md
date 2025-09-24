    # Sentiment Classifier Model Card

## Overview
This model classifies text into positive or negative sentiment. 
It is trained on `data/sentiment/train.csv` and validated on `data/sentiment/dev.csv`.

---

## Data
- **Train:** `data/sentiment/train.csv`
- **Dev:** `data/sentiment/dev.csv`
- **Test:** `data/sentiment/test.csv` (hidden labels for evaluation)

---

## Approach
- Baseline: **TF-IDF + Logistic Regression**
- TF-IDF features:
  - Lowercased text
  - Unigrams + bigrams
  - Max 20,000 features
- Logistic Regression:
  - Balanced class weights
  - Max 200 iterations

---

## Performance on Dev
- Evaluated using `classification_report`
- Produces F1 scores for positive and negative classes
- Baseline is lightweight and CPU-friendly

---

## Error Analysis
- Short or ambiguous texts can be misclassified
- Code-switching (e.g., mixed English + other languages) affects accuracy
- Emojis or sarcastic comments may confuse the model

---

## Robustness Observations
- TF-IDF + Logistic Regression handles typos and emojis reasonably well
- Non-English text can reduce performance
- Short texts may be misclassified

---

## Run Instructions
```bash
pip install -r requirements.txt
python src/train.py
# Output: submissions/sentiment_test_predictions.csv
