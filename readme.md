# Natural Language Processing and Sentiment Analysis

A comparative study of sentiment classification approaches on the IMDB movie review dataset (50,000 reviews) — spanning classical ML, feature engineering (BoW vs. TF-IDF), a from-scratch CNN, and a pretrained transformer baseline (DistilBERT). The project builds a full text-preprocessing pipeline and benchmarks eight approaches against each other on accuracy, precision/recall/F1, and error metrics.

## Overview

Given a movie review, the goal is to classify its sentiment as **positive** or **negative**. Rather than assuming a single "best" model, this project systematically compares linear, probabilistic, distance-based, and tree-based classical ML methods, two feature representations (Bag-of-Words vs. TF-IDF), a custom CNN trained from scratch, and a pretrained transformer used zero-shot — to understand *why* each approach performs the way it does on this task, not just which one wins.

## Dataset

- **Source:** [IMDB Dataset of 50K Movie Reviews](https://ai.stanford.edu/~amaas/data/sentiment/)
- **Size:** 50,000 reviews, balanced between positive and negative labels
- **Format:** CSV with two columns — `review` (raw text) and `sentiment` (positive/negative)

> The dataset is not included in this repo due to size. Download `IMDB_Dataset.csv` and place it in the project root before running the notebook.

## Pipeline

1. **Text cleaning** — strip HTML tags, remove punctuation/numbers, lowercase, remove stopwords, apply Porter stemming
2. **Feature extraction** — Bag-of-Words (`CountVectorizer`) and TF-IDF (`TfidfVectorizer`), both capped at 1,500 features, evaluated head-to-head
3. **Train/test split** — 75/25 split for classical models, 80/20 for the CNN
4. **Model training** — six classical classifiers, a from-scratch CNN, and a pretrained transformer baseline, all evaluated on the same task
5. **Evaluation** — accuracy, confusion matrix, precision/recall/F1, MSE, R²

## Models Compared

| Model | Features | Accuracy |
|---|---|---|
| **Logistic Regression** | **TF-IDF** | **87.35%** |
| Logistic Regression | Bag-of-Words | 87.13% |
| MLP (Neural Network) | Bag-of-Words | 86.31% |
| DistilBERT (pretrained, zero-shot) | Raw text | 85.40% |
| CNN (trained from scratch) | Tokenized sequences | 84.37% |
| Random Forest | Bag-of-Words | 77.94% |
| Naive Bayes | Bag-of-Words | 76.23% |
| Decision Tree | Bag-of-Words | 71.78% |
| KNN (k=3) | Bag-of-Words | 62.52% |

*DistilBERT evaluated zero-shot (no fine-tuning) on a random 500-review sample of the dataset, using the `distilbert-base-uncased-finetuned-sst-2-english` checkpoint.*

**Notable finding:** a simple, well-engineered Logistic Regression classifier on TF-IDF features *outperformed* a pretrained transformer used zero-shot, and came close to a purpose-trained CNN. This is a useful reminder that feature engineering and strong baselines matter — bigger models aren't automatically better, especially without task-specific fine-tuning.

## Accuracy vs. Inference Cost

Accuracy alone doesn't determine the right model for production — inference cost matters. Per-review latency was measured for the three strongest models on a common 100-review batch:

| Model | Accuracy | Latency (ms/review) |
|---|---|---|
| LR (TF-IDF) | 87.35% | **0.01 ms** |
| CNN | 84.37% | 1.94 ms |
| DistilBERT (zero-shot) | 85.40% | 238.23 ms |

The TF-IDF + Logistic Regression pipeline is roughly **20,000x faster per prediction** than the pretrained transformer, while also being the most accurate model in this comparison — a clear illustration of why "the biggest model" and "the best model for the job" are often different answers, and why accuracy/cost tradeoffs matter as much as raw accuracy when choosing a model for production.

## Tech Stack

- **Language:** Python
- **Classical ML:** scikit-learn, NLTK
- **Deep learning:** TensorFlow / Keras (CNN)
- **Transformers:** HuggingFace `transformers` (DistilBERT, zero-shot inference)
- **Data / visualization:** pandas, NumPy, matplotlib, seaborn

## Project Structure

```
├── Natural_Language_Processing_Sentiment_Analysis.ipynb   # Main notebook
├── IMDB_Dataset.csv                                       # Dataset (not included — see above)
└── README.md
```

## Getting Started

```bash
git clone <repo-url>
cd natural-language-processing-and-sentiment-analysis
pip install numpy pandas matplotlib seaborn scikit-learn nltk tensorflow transformers torch
```

Download the dataset, place it in the project root, then run the notebook top to bottom. Note: the CNN training and DistilBERT inference steps are the slowest parts of the notebook (a few minutes each on CPU).

## Key Takeaways

- Feature engineering (cleaning + stemming + TF-IDF) gave a small but consistent edge over raw Bag-of-Words counts, and TF-IDF + Logistic Regression was the best-performing approach overall.
- A well-tuned linear model can match or beat both a custom CNN and a pretrained transformer used zero-shot — a reminder to establish strong simple baselines before reaching for more complex architectures.
- Zero-shot transformer performance, while strong out of the box, didn't automatically beat a properly feature-engineered classical pipeline on this dataset — fine-tuning would likely close or reverse that gap.
- The accuracy leader was also the fastest by a huge margin (roughly 20,000x lower per-review latency than the transformer) — a strong argument for evaluating models on cost as well as accuracy before choosing one for production.
- Distance-based methods (KNN) struggled significantly in high-dimensional sparse space, consistent with the curse of dimensionality.

## Author

**Hetul Mehta**
[LinkedIn](https://www.linkedin.com/in/hetulmehta/) · [GitHub](https://github.com/mehtahetul/)
