import streamlit as st
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter
import seaborn as sns
from textblob import TextBlob
import nltk
import re
from nltk.corpus import stopwords

# ---- Streamlit configuration ----
st.set_page_config(page_title="Text Analysis", layout="wide")
st.title("Text Analysis / Tweets")
st.write("Upload your CSV file and explore textual data.")

# ---- Stopwords setup ----
nltk.download("stopwords")
STOPWORDS = set(stopwords.words("english"))  # change to 'french' if needed

# ---- Text cleaning function ----
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)  # keep only alphabetic characters
    words = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(words)

# ---- File uploader ----
uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
keyword = st.text_input("Filter by keyword (optional)")

if not uploaded_file:
    st.stop()  # no file uploaded, stop execution

# ---- Read CSV ----
df = pd.read_csv(uploaded_file, encoding="latin-1")

# ---- Check for text column ----
if "text" not in df.columns:
    st.error("Column 'text' not found in the uploaded CSV.")
    st.stop()

# ---- Data cleaning ----
df = df.dropna(subset=["text"])
df["text"] = df["text"].astype(str)
df["clean_text"] = df["text"].apply(clean_text)

# ---- Keyword filter ----
if keyword:
    pattern = rf"\b{re.escape(keyword.lower())}\b"
    df = df[df["clean_text"].str.contains(pattern, na=False, regex=True)]

if df.empty:
    st.warning("No data matches your filter.")
    st.stop()

# ---- Display data preview ----
st.subheader("Filtered Data Preview")
st.dataframe(df.head(10))

# ---- Word Cloud ----
st.subheader("Word Cloud")
text = " ".join(df["clean_text"])
wc = WordCloud(width=800, height=400, background_color="white").generate(text)
fig, ax = plt.subplots()
ax.imshow(wc, interpolation="bilinear")
ax.axis("off")
st.pyplot(fig)

# ---- Most Frequent Words ----
st.subheader("Most Frequent Words")
words = text.split()
common = Counter(words).most_common(20)
common_df = pd.DataFrame(common, columns=["word", "count"])
fig, ax = plt.subplots()
sns.barplot(x="count", y="word", data=common_df, ax=ax)
st.pyplot(fig)

# ---- Sentiment Analysis ----
st.subheader("Sentiment Analysis")
df["sentiment"] = df["clean_text"].apply(lambda x: TextBlob(x).sentiment.polarity)
st.bar_chart(df["sentiment"])

# ---- Summary Statistics ----
st.subheader("Summary Statistics")
st.write(f"Total number of texts: {len(df)}")
st.write(f"Average sentiment score: {df['sentiment'].mean():.3f}")
