import streamlit as st
import pandas as pd

# Initialize NLTK data first
from modules.initialization import download_nltk_data
download_nltk_data()

from modules.text_cleaning import TextCleaner
from modules.analysis import SentimentAnalyzer, top_n_words, sentiment_over_time, sentiment_by_period
from modules.visualization import plot_wordcloud, plot_word_frequency, plot_sentiment_distribution, plot_sentiment_over_time, plot_sentiment_by_period

st.set_page_config(page_title="Text Analysis", layout="wide")
st.title("📊 Text Analysis Dashboard")

# Sidebar
st.sidebar.header("Configuration")
lang = st.sidebar.selectbox("Language", ["english", "french"])
lemmatize = st.sidebar.checkbox("Use lemmatization", value=True)
sentiment_method = st.sidebar.selectbox("Sentiment method", ["vader", "textblob"])

uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if not uploaded_file:
    st.stop()

# Cache resources
@st.cache_resource
def get_cleaner(lang, lemmatize):
    return TextCleaner(lang=lang, lemmatize=lemmatize)

@st.cache_resource
def get_analyzer(method):
    return SentimentAnalyzer(method=method)

df = pd.read_csv(uploaded_file, encoding="latin-1")

cleaner = get_cleaner(lang, lemmatize)
analyzer = get_analyzer(sentiment_method)

df["clean_text"] = cleaner.clean_series(df["text"])
df["sentiment"] = analyzer.polarity_series(df["clean_text"])

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📋 Data", "☁️ Word Cloud", "📈 Sentiment", "📅 Temporal Analysis", "📅 Sentiment by Period"])

with tab1:
    st.dataframe(df.head())

with tab2:
    text = " ".join(df["clean_text"])
    plot_wordcloud(text)
    common_df = top_n_words(df["clean_text"])
    plot_word_frequency(common_df)

with tab3:
    plot_sentiment_distribution(df)

with tab4:
    if "date" in df.columns:
        trend = sentiment_over_time(df)
        plot_sentiment_over_time(trend)

with tab5:
    if "Time of Tweet" in df.columns:
        period_stats = sentiment_by_period(df)
        st.subheader("📅 Sentiment by Time of Tweet")
        plot_sentiment_by_period(period_stats)

with st.container():
    st.subheader("Global Dashboard")
    total_texts = len(df)
    avg_sentiment = df["sentiment"].mean()
    pos = (df["sentiment"] > 0.05).sum()
    neu = ((df["sentiment"] >= -0.05) & (df["sentiment"] <= 0.05)).sum()
    neg = (df["sentiment"] < -0.05).sum()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Texts", total_texts)
    col2.metric("Average Sentiment", f"{avg_sentiment:.2f}")
    col3.metric("Positive", pos)
    col4.metric("Negative", neg)