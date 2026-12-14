pip install pandas scikit-learn nltk

raw = pd.read_csv('IMDB Dataset.csv')
print(raw.columns.tolist())
print(raw.head(3))

raw = pd.read_csv('IMDB Dataset.csv')
print(raw.dtypes)
print(raw.nunique())
print(raw.head(3).T)

raw = pd.read_csv('IMDB Dataset.csv', engine='python', on_bad_lines='skip')
print(raw.columns.tolist())
print(raw['sentiment'].value_counts())

df = pd.read_csv('IMDB Dataset.csv', engine='python', on_bad_lines='skip').dropna()

import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

nltk.download('stopwords', quiet=True)
STOP = set(stopwords.words('english'))
stemmer = PorterStemmer()

def clean(text):
    text = re.sub(r'<.*?>', ' ', str(text).lower())   # remove HTML tags
    text = re.sub(r'[^a-z\s]', ' ', text)              # remove punctuation/digits
    return ' '.join(stemmer.stem(w) for w in text.split() if w not in STOP)

# Load (already working)
df = pd.read_csv('IMDB Dataset.csv', engine='python', on_bad_lines='skip').dropna()

# Sample for speed, then clean
df = df.sample(10000, random_state=42)
df['clean'] = df['review'].apply(clean)
y = (df['sentiment'] == 'positive').astype(int)

# Split and vectorize
X_train, X_test, y_train, y_test = train_test_split(
    df['clean'], y, test_size=0.2, random_state=42)
vec = CountVectorizer(max_features=5000)
Xtr = vec.fit_transform(X_train)
Xte = vec.transform(X_test)

# Train and evaluate both models
models = {
    'Naive Bayes': MultinomialNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000),
}
for name, model in models.items():
    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    print(f'\n=== {name} ===')
    print(f'Accuracy: {accuracy_score(y_test, preds):.3f}')
    print('Confusion matrix (rows = actual, cols = predicted):')
    print(confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds, target_names=['negative', 'positive']))

# Most frequent words per sentiment
pos_words = Counter(' '.join(df[y == 1]['clean']).split())
neg_words = Counter(' '.join(df[y == 0]['clean']).split())
print('\nTop 10 positive words:', pos_words.most_common(10))
print('Top 10 negative words:', neg_words.most_common(10))

pos_c = Counter(' '.join(df[y == 1]['clean']).split())
neg_c = Counter(' '.join(df[y == 0]['clean']).split())
common = [w for w in pos_c if pos_c[w] + neg_c[w] > 100]
ratio = sorted(common, key=lambda w: pos_c[w] / (neg_c[w] + 1), reverse=True)
print('Most positive-leaning:', [(w, pos_c[w], neg_c[w]) for w in ratio[:10]])
print('Most negative-leaning:', [(w, pos_c[w], neg_c[w]) for w in ratio[-10:]])