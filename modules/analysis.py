import pandas as pd
from textblob import TextBlob
from nltk.sentiment import SentimentIntensityAnalyzer
from collections import Counter

class SentimentAnalyzer:
    """Analyseur de sentiment basé sur VADER ou TextBlob."""
    def __init__(self, method: str = 'vader'):
        self.method = method
        if method == 'vader':
            self.sia = SentimentIntensityAnalyzer()
        else:
            self.sia = None

    def polarity(self, text: str) -> float:
        if not text:
            return 0.0
        if self.method == 'vader':
            return self.sia.polarity_scores(text)['compound']
        elif self.method == 'textblob':
            return TextBlob(text).sentiment.polarity
        else:
            raise ValueError("Invalid method: choose 'vader' or 'textblob'.")

    def polarity_series(self, series: pd.Series) -> pd.Series:
        return series.apply(self.polarity)

def top_n_words(texts: pd.Series, n=20):
    """Retourne les N mots les plus fréquents."""
    all_words = " ".join(texts).split()
    common = Counter(all_words).most_common(n)
    return pd.DataFrame(common, columns=["word", "count"])

def sentiment_over_time(df: pd.DataFrame, date_col='date', sentiment_col='sentiment'):
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    daily = df.groupby(df[date_col].dt.date)[sentiment_col].mean().reset_index()
    return daily