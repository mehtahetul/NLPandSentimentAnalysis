# Sentiment Analysis: A Model Benchmark

Classifies IMDB movie reviews as **positive** or **negative**, and compares 6 classical machine learning models with a pretrained transformer (DistilBERT) on **accuracy** and **inference speed**.

**Best classical model:** Logistic Regression on TF-IDF features, with **87.48%** accuracy on 12,396 test reviews.

## Dataset

[IMDB Dataset of 50K Movie Reviews](https://ai.stanford.edu/~amaas/data/sentiment/): 50,000 reviews, half positive and half negative. After removing 418 duplicate reviews, 49,582 remain.

`IMDB_Dataset.csv` is included in this repository. It has two columns, `review` and `sentiment`.

## How it works

1. **Clean the text:** remove HTML tags, keep letters only, lowercase, remove stopwords (but keep "not"), apply Porter stemming.
2. **Split the data:** 75% train, 25% test, with the same share of positive and negative reviews in both.
3. **Build features:** Bag-of-Words and TF-IDF, each with the 1,500 most frequent words. Both learn their vocabulary from the training reviews only.
4. **Train 6 classical models** on the same features and the same split.
5. **Compare with DistilBERT** on the same 500 test reviews.
6. **Measure latency** on the CPU, from raw review text to prediction.

## Results

| Model | Features | Test accuracy |
|---|---|---|
| **Logistic Regression** | **TF-IDF** | **87.48%** |
| Logistic Regression | Bag-of-Words | 87.07% |
| MLP | Bag-of-Words | 86.45% |
| Random Forest (100 trees) | Bag-of-Words | 83.08% |
| Naive Bayes | Bag-of-Words | 76.62% |
| Decision Tree | Bag-of-Words | 71.72% |
| KNN (k=3) | Bag-of-Words | 64.77% |

The DistilBERT comparison and the latency measurements are in sections 7 to 9 of the notebook.

## Takeaways

- A simple linear model was the most accurate of the classical models, ahead of the MLP and the tree-based models.
- TF-IDF gave Logistic Regression a small gain over plain word counts (87.07% to 87.48%).
- KNN did worst. With 1,500 sparse features, distances between reviews say little about their sentiment.

## Limitations

- DistilBERT was not trained on IMDB. The version used was fine-tuned on another movie-review dataset (SST-2), and reviews longer than 512 tokens are cut.
- DistilBERT is tested on a 500-review sample because it is slow on a CPU, so its accuracy is less precise than the scores in the table.
- Word-count features ignore word order, so phrases such as "not good" are only partly captured.

## Run it

**Google Colab:** open [the notebook in Colab](https://colab.research.google.com/github/mehtahetul/NLPandSentimentAnalysis/blob/main/Sentiment_Analysis_Benchmark.ipynb) and choose *Runtime → Run all*. The dataset is read from this repository.

**Locally:**

```bash
git clone https://github.com/mehtahetul/NLPandSentimentAnalysis.git
cd NLPandSentimentAnalysis
pip install numpy pandas matplotlib seaborn scikit-learn nltk transformers torch jupyter
jupyter notebook Sentiment_Analysis_Benchmark.ipynb
```

## Files

```
Sentiment_Analysis_Benchmark.ipynb   full pipeline and results
IMDB_Dataset.csv                     the dataset
README.md
```

## Tech stack

Python, pandas, scikit-learn, NLTK, Hugging Face Transformers, Matplotlib, seaborn

## Author

**Hetul Mehta** · [LinkedIn](https://www.linkedin.com/in/hetulmehta/) · [GitHub](https://github.com/mehtahetul/)
