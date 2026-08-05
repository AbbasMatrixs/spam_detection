# Task 2 – Email Spam Detection

## Overview
A Naive Bayes text classifier that predicts whether a message is spam or ham (not spam), using TF-IDF features.

## Dataset
SMS Spam Collection Dataset — 5,572 labeled messages (4,825 ham, 747 spam). See root `dataset_links.txt` for source link.

## Pipeline
1. **Text cleaning:** lowercase, remove numbers/punctuation, remove English stopwords.
2. **Feature engineering:** TF-IDF vectorization (top 3,000 features).
3. **Classifier:** Multinomial Naive Bayes.

## Results
- **Test Accuracy:** 97.2%
- Spam precision: 0.99, Spam recall: 0.80, F1: 0.88
- Confusion matrix: `outputs/confusion_matrix.png`
- Full report in `report/DEVSKD_AI_Internship_Report.pdf`

## Custom Email Testing
10 handwritten test emails included in `src/spam_detector.py` (see script output). Correctly identified 9/10 — one borderline promotional message ("Limited time offer: 90% off...") was misclassified as ham, reflecting the model's lower recall on spam class.

## Limitations
- Struggles with borderline promotional language that doesn't use "classic" spam keywords.
- Class imbalance (86% ham vs 14% spam) causes lower recall on spam.
- No understanding of context/sarcasm — treats words independently (bag-of-words assumption).
- Not tested on non-English text or highly obfuscated spam (e.g. "fr33" instead of "free").

## How to Run
```bash
cd task2_spam_detection/src
python spam_detector.py
```
Output: trained model + vectorizer saved to `../models/`, confusion matrix saved to `../outputs/`.