import re
import pandas as pd
import nltk
from collections import Counter
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from textblob import TextBlob

nltk.download('stopwords')
stopwords = set(nltk.corpus.stopwords.words('english'))

df = pd.read_csv('data/test.csv', nrows=5000, encoding='latin-1')

# 🔹 1. Met en minuscules et enlève les caractères non alphabétiques
all_text = ' '.join(df['text'].dropna()).lower()
all_text = re.sub(r'[^a-z\s]', '', all_text)  # garde uniquement lettres et espaces

# 🔹 2. Tokenize et filtre les stopwords
words_filtered = [w for w in all_text.split() if w not in stopwords and len(w) > 1]

# 🔹 3. Compte la fréquence
frequency_distribution = Counter(words_filtered)
freq_series = pd.Series(frequency_distribution).sort_values(ascending=False)

# 🔹 4. Top 20
freq_series.head(20).plot.bar(figsize=(12,6))
plt.title("Top 20 des mots les plus fréquents (après nettoyage)")
plt.xlabel("Mots")
plt.ylabel("Fréquence")
plt.show()

wordcloud = WordCloud(width=800, height=400, stopwords=stopwords).generate(' '.join(words_filtered))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.show()

df['sentiment'] = df['text'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
df['sentiment'].hist(bins=20)
plt.show()

