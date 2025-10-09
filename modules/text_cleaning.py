import re
from typing import Optional, Set
import pandas as pd
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

LEMMATIZER = WordNetLemmatizer()

def _nltk_pos_to_wordnet_pos(tag):
    """Converts NLTK POS tags to WordNet format for accurate lemmatization."""
    if tag.startswith('J'):
        return wordnet.ADJ
    if tag.startswith('V'):
        return wordnet.VERB
    if tag.startswith('N'):
        return wordnet.NOUN
    if tag.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN

class TextCleaner:
    """
    Class responsible for text cleaning and normalization.
    - Removes URLs, mentions, special characters, numbers
    - Handles stopwords and lemmatization
    """
    def __init__(self, lang: str = 'english', lemmatize: bool = True, extra_stopwords: Optional[Set[str]] = None):
        self.lang = lang
        self.lemmatize = lemmatize
        self.stopwords = set(stopwords.words(lang)) if lang in ['english','french'] else set()
        if extra_stopwords:
            self.stopwords |= set(extra_stopwords)

    def clean(self, text: str, keep_emojis: bool = False) -> str:
        if pd.isna(text):
            return ""
        t = str(text).lower()
        t = re.sub(r"http\S+|www\.\S+", " ", t)
        t = re.sub(r"@\w+", " ", t)
        t = re.sub(r"#", " ", t)
        if not keep_emojis:
            t = re.sub(r"[^\w\s]", " ", t)
        t = re.sub(r"\d+", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        tokens = [w for w in t.split() if w and w not in self.stopwords]
        if self.lemmatize and tokens:
            pos_tags = pos_tag(tokens)
            tokens = [LEMMATIZER.lemmatize(w, _nltk_pos_to_wordnet_pos(p)) for w, p in pos_tags]
        return " ".join(tokens)

    def clean_series(self, series: pd.Series) -> pd.Series:
        """Cleans a complete Pandas series."""
        return series.apply(self.clean)