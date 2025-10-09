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

# Text column configuration
text_column = st.sidebar.text_input(
    "Text column name", 
    value="text", 
    help="Enter the name of the column containing text data to analyze"
)

# Word filter configuration
word_filter = st.sidebar.text_input(
    "Filter by word (optional)", 
    value="", 
    help="Enter a word to filter data. Only rows containing this word will be analyzed."
)

# Performance optimization for large datasets
st.sidebar.markdown("---")
st.sidebar.subheader("⚡ Performance Settings")

# Dataset size warning and sampling
if uploaded_file:
    # Get file size for estimation
    file_size = len(uploaded_file.getvalue())
    estimated_rows = file_size // 100  # Rough estimation
    
    if estimated_rows > 100000:  # More than 100k rows
        st.sidebar.warning(f"⚠️ Large dataset detected (~{estimated_rows:,} rows)")
        st.sidebar.info("💡 Consider using sampling for faster processing")
        
        use_sampling = st.sidebar.checkbox("Enable sampling", value=True)
        if use_sampling:
            sample_size = st.sidebar.slider(
                "Sample size", 
                min_value=1000, 
                max_value=min(50000, estimated_rows), 
                value=min(10000, estimated_rows),
                step=1000,
                help="Number of rows to randomly sample for analysis"
            )
        else:
            sample_size = None
    else:
        use_sampling = False
        sample_size = None
else:
    use_sampling = False
    sample_size = None

if not uploaded_file:
    st.stop()

# Cache resources
@st.cache_resource
def get_cleaner(lang, lemmatize):
    return TextCleaner(lang=lang, lemmatize=lemmatize)

@st.cache_resource
def get_analyzer(method):
    return SentimentAnalyzer(method=method)

@st.cache_data
def load_and_process_data(uploaded_file, text_column, sample_size=None):
    """Load and optionally sample data with caching."""
    df = pd.read_csv(uploaded_file, encoding="latin-1")
    
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    
    return df

# Load data with caching and optional sampling
with st.spinner("📊 Loading data..."):
    df = load_and_process_data(uploaded_file, text_column, sample_size)

# Validate that the specified text column exists
if text_column not in df.columns:
    st.error(f"❌ Column '{text_column}' not found in the uploaded file.")
    st.write("Available columns:", list(df.columns))
    st.stop()

# Show dataset info and performance recommendations
if sample_size and len(df) == sample_size:
    st.info(f"📊 Using random sample of {len(df):,} rows for faster processing")
elif len(df) > 100000:
    st.warning("⚠️ Large dataset detected! Processing may take several minutes.")
    st.info("💡 **Performance Tips:**\n"
            "- Enable sampling for faster analysis\n"
            "- Disable lemmatization for speed\n"
            "- Use VADER instead of TextBlob for sentiment analysis")

cleaner = get_cleaner(lang, lemmatize)
analyzer = get_analyzer(sentiment_method)

# Process text with progress bar
progress_bar = st.progress(0)
status_text = st.empty()

status_text.text("🧹 Cleaning text...")
progress_bar.progress(25)
df["clean_text"] = cleaner.clean_series(df[text_column])

status_text.text("📈 Analyzing sentiment...")
progress_bar.progress(75)
df["sentiment"] = analyzer.polarity_series(df["clean_text"])

progress_bar.progress(100)
status_text.text("✅ Processing complete!")

# Clear progress indicators after a short delay
import time
time.sleep(1)
progress_bar.empty()
status_text.empty()

# Apply word filter if specified
if word_filter.strip():
    # Filter rows where clean_text contains the specified word (whole word match)
    mask = df["clean_text"].str.contains(r'\b' + word_filter.strip() + r'\b', case=False, na=False)
    df = df[mask].reset_index(drop=True)
    
    # Show filter results
    if len(df) == 0:
        st.warning(f"⚠️ No rows found containing the word '{word_filter}'. Please try a different word.")
        st.stop()
    else:
        st.success(f"✅ Filtered to {len(df)} rows containing the word '{word_filter}'")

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
    
    # Show filter status if active
    if word_filter.strip():
        st.info(f"🔍 Currently filtering by word: '{word_filter}'")