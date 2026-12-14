\# IMDB Movie Review Sentiment Analysis



Classifies IMDB movie reviews as positive or negative using Naive Bayes and Logistic Regression.



\## Setup

1\. Download `IMDB Dataset.csv` from Kaggle ("IMDB Dataset of 50K Movie Reviews") and place it in this folder.

2\. Install the requirements: `pip install -r requirements.txt`

3\. Run: `python sentiment\_analysis.py`



\## Results (10,000-review sample, 80/20 split)

| Model | Accuracy |

|---|---|

| Naive Bayes | \~84% |

| Logistic Regression | \~85% |



\## Method

Text cleaning (lowercasing, HTML/punctuation removal, stop words, Porter stemming), CountVectorizer features, confusion matrices, and word-frequency analysis.

