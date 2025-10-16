import streamlit as st
import pandas as pd

# Initialize NLTK data first
from modules.initialization import download_nltk_data
download_nltk_data()

from modules.text_cleaning import TextCleaner
from modules.analysis import SentimentAnalyzer, top_n_words, sentiment_over_time, sentiment_by_period
from modules.visualization import plot_wordcloud, plot_word_frequency, plot_sentiment_distribution, plot_sentiment_over_time, plot_sentiment_by_period
from modules.step_analysis import analyze_text_step_by_step, display_step_by_step_analysis, get_demo_datasets

st.set_page_config(page_title="Text Analysis Dashboard", layout="wide", page_icon="📊")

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

# Analysis logic for Upload and Demo tabs
def run_analysis(uploaded_file, text_column, word_filter, sample_size=None):
    """Run the complete analysis pipeline"""
    if not uploaded_file:
        return None
    
    # Load data with caching and optional sampling
    with st.spinner("📊 Loading data..."):
        df = load_and_process_data(uploaded_file, text_column, sample_size)

    # Validate that the specified text column exists
    if text_column not in df.columns:
        st.error(f"❌ Column '{text_column}' not found in the uploaded file.")
        st.write("Available columns:", list(df.columns))
        return None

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
            return None
        else:
            st.success(f"✅ Filtered to {len(df)} rows containing the word '{word_filter}'")

    return df

# Main navigation tabs
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🏠 Accueil", 
    "📁 Upload Dataset", 
    "🎯 Demo Datasets", 
    "✍️ Single Text Analysis",
    "📊 Advanced Analytics",
    "❓ Help & FAQ",
    "📧 Contact Me"
])

# Home Tab
with tab1:
    st.title("📊 Text Analysis Dashboard")
    st.markdown("---")
    
    # Project Description
    st.header("🎯 About the Project")
    st.markdown("""
    Welcome to the **Text Analysis Dashboard**! This application allows you to analyze sentiments 
    in your text data in an interactive and intuitive way.
    
    ### 🚀 Main Features:
    - **Sentiment Analysis**: Automatic detection of positive, negative and neutral sentiments
    - **Advanced Text Processing**: Cleaning, tokenization, lemmatization
    - **Interactive Visualizations**: Word clouds, distribution charts, temporal analysis
    - **Word-by-word Analysis**: Individual sentiment score visualization
    - **Multilingual Support**: English and French
    """)
    
    # How to use section
    st.header("📖 How to Use the Application")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("📁 Upload Dataset")
        st.markdown("""
        - Upload your CSV file
        - Specify the column containing text
        - Filter by word if necessary
        - View the results
        """)
    
    with col2:
        st.subheader("🎯 Demo Datasets")
        st.markdown("""
        - Test with sample data
        - Perfect for discovering features
        - No download required
        """)
    
    with col3:
        st.subheader("✍️ Single Text Analysis")
        st.markdown("""
        - Analyze a single text
        - Follow the process step by step
        - Visualize each word's scores
        """)
    
    # Technologies section
    st.header("🛠️ Technologies Used")
    
    tech_col1, tech_col2, tech_col3 = st.columns(3)
    
    with tech_col1:
        st.markdown("""
        **📊 Sentiment Analysis:**
        - VADER (Valence Aware Dictionary and sEntiment Reasoner)
        - TextBlob
        - NLTK Sentiment
        """)
    
    with tech_col2:
        st.markdown("""
        **🔧 Text Processing:**
        - NLTK (Natural Language Toolkit)
        - Tokenization and lemmatization
        - Stopword removal
        """)
    
    with tech_col3:
        st.markdown("""
        **📈 Visualization:**
        - Streamlit
        - Matplotlib
        - WordCloud
        - Pandas
        """)
    
    # Quick start
    st.header("🚀 Quick Start")
    st.info("""
    **To get started:** Navigate to the "✍️ Single Text Analysis" tab and try analyzing a simple text 
    like "I love this product!" to see how sentiment analysis works.
    """)

# Contact Tab
with tab7:
    st.title("📧 Contact Me")
    st.markdown("---")
    
    # Profile section
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("""
        <div style="text-align: center;">
            <div style="width: 150px; height: 150px; background: linear-gradient(45deg, #667eea 0%, #764ba2 100%); 
                        border-radius: 50%; margin: 0 auto 20px; display: flex; align-items: center; justify-content: center; 
                        font-size: 60px; color: white;">👨‍💻</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.header("Ahmed BEN MOUSSA")
        st.subheader("Data Science & Machine Learning Developer")
        st.markdown("""
        Passionate about data analysis and artificial intelligence, I develop innovative solutions 
        to extract valuable insights from text data.
        """)
    
    # Contact buttons
    st.markdown("---")
    st.header("🔗 Contact Links")
    
    contact_col1, contact_col2, contact_col3 = st.columns(3)
    
    with contact_col1:
        st.markdown("""
        <div style="text-align: center; padding: 20px; border: 2px solid #0077b5; border-radius: 10px; margin: 10px;">
            <h3>🔗 LinkedIn</h3>
            <p>Connect with me on LinkedIn</p>
            <a href="https://www.linkedin.com/in/ahmed-ben-moussa/" target="_blank" 
               style="background-color: #0077b5; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; display: inline-block;">
                View Profile
            </a>
        </div>
        """, unsafe_allow_html=True)
    
    with contact_col2:
        st.markdown("""
        <div style="text-align: center; padding: 20px; border: 2px solid #333; border-radius: 10px; margin: 10px;">
            <h3>🐙 GitHub</h3>
            <p>Discover my projects on GitHub</p>
            <a href="https://github.com/ahmed14789" target="_blank" 
               style="background-color: #333; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; display: inline-block;">
                View Projects
            </a>
        </div>
        """, unsafe_allow_html=True)
    
    with contact_col3:
        st.markdown("""
        <div style="text-align: center; padding: 20px; border: 2px solid #ea4335; border-radius: 10px; margin: 10px;">
            <h3>📧 Email</h3>
            <p>Contact me by email</p>
            <a href="mailto:ahmed.benmoussa.pro@gmail.com" 
               style="background-color: #ea4335; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; display: inline-block;">
                Send Email
            </a>
        </div>
        """, unsafe_allow_html=True)
    
    # About the project
    st.markdown("---")
    st.header("💡 About This Project")
    st.markdown("""
    This **Text Analysis Dashboard** was developed to demonstrate sentiment analysis capabilities 
    and natural language processing. The application uses cutting-edge technologies to provide 
    accurate analysis and interactive visualizations.
    
    ### 🎯 Project Goals:
    - Make sentiment analysis accessible to everyone
    - Provide clear and understandable visualizations
    - Offer an intuitive user experience
    - Demonstrate NLP best practices
    
    ### 🤝 Collaboration:
    If you would like to contribute to this project or use it in your own applications, 
    feel free to fork my repository on GitHub!
    """)

# Sidebar Configuration (available for all tabs)
st.sidebar.header("⚙️ Configuration")
lang = st.sidebar.selectbox("Language", ["english", "french"], help="Select the language for text processing", key="sidebar_lang")
lemmatize = st.sidebar.checkbox("Use lemmatization", value=True, help="Reduce words to their root form for better analysis", key="sidebar_lemmatize")
sentiment_method = st.sidebar.selectbox("Sentiment method", ["vader", "textblob"], help="Choose between VADER (better for social media) or TextBlob (simpler)", key="sidebar_sentiment")

# Upload Dataset Tab
with tab2:
    st.header("📁 Upload Your Dataset")
    st.markdown("""
    **Upload your CSV file** and analyze sentiments in your text data.
    This feature allows you to analyze large volumes of data efficiently.
    """)
    
    # Upload configuration
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], help="Select a CSV file containing your text data", key="upload_file")
    text_column = st.text_input(
        "Text column name", 
        value="text", 
        help="Enter the name of the column containing text data to analyze",
        key="upload_text_column"
    )
    word_filter = st.text_input(
        "Filter by word (optional)", 
        value="", 
        help="Enter a word to filter data. Only rows containing this word will be analyzed.",
        key="upload_word_filter"
    )
    
    # Performance settings
    st.markdown("---")
    st.subheader("⚡ Performance Settings")
    
    if uploaded_file:
        # Get file size for estimation
        file_size = len(uploaded_file.getvalue())
        estimated_rows = file_size // 100  # Rough estimation
        
        if estimated_rows > 100000:  # More than 100k rows
            st.warning(f"⚠️ Large dataset detected (~{estimated_rows:,} rows)")
            st.info("💡 Consider using sampling for faster processing")
            
            use_sampling = st.checkbox("Enable sampling", value=True, key="upload_sampling")
            if use_sampling:
                sample_size = st.slider(
                    "Sample size", 
                    min_value=1000, 
                    max_value=min(50000, estimated_rows), 
                    value=min(10000, estimated_rows),
                    step=1000,
                    help="Number of rows to randomly sample for analysis",
                    key="upload_sample_size"
                )
            else:
                sample_size = None
        else:
            use_sampling = False
            sample_size = None
    else:
        use_sampling = False
        sample_size = None
        st.info("👆 Please upload a CSV file to begin analysis")

# Demo Datasets Tab
with tab3:
    st.header("🎯 Try Demo Datasets")
    st.markdown("""
    **Test the application** with ready-to-use sample data.
    Perfect for discovering features without having to prepare your own data.
    """)
    
    demo_datasets = get_demo_datasets()
    selected_demo = st.selectbox("Select Demo Dataset", list(demo_datasets.keys()), key="demo_dataset")
    uploaded_file = None  # Will load demo data
    text_column = "text"
    word_filter = st.text_input(
        "Filter by word (optional)", 
        value="", 
        help="Enter a word to filter data. Only rows containing this word will be analyzed.",
        key="demo_word_filter"
    )
    
    if selected_demo and selected_demo != "No Demo Data Available":
        demo_path = demo_datasets[selected_demo]
        try:
            uploaded_file = open(demo_path, 'rb')
            st.success(f"📊 Using demo dataset: **{selected_demo}**")
            
            # Add a button to start analysis
            if st.button("🚀 Start Analysis", key="demo_start_analysis"):
                st.session_state.demo_analysis_started = True
        except FileNotFoundError:
            st.error(f"Demo dataset not found: {demo_path}")
    elif selected_demo == "No Demo Data Available":
        st.warning("⚠️ No demo datasets found in the demo_data folder.")
        st.info("💡 You can add CSV files to the demo_data folder to use them as demo datasets.")
    
    # Run analysis if demo dataset is selected and analysis is started
    if uploaded_file and st.session_state.get('demo_analysis_started', False):
        df = run_analysis(uploaded_file, text_column, word_filter)
        
        if df is not None:
            # Analysis tabs
            analysis_tab1, analysis_tab2, analysis_tab3, analysis_tab4, analysis_tab5 = st.tabs([
                "📋 Data", "☁️ Word Cloud", "📈 Sentiment", "📅 Temporal Analysis", "📅 Sentiment by Period"
            ])

            with analysis_tab1:
                st.subheader("📋 Dataset Overview")
                st.markdown("""
                **Overview of demo data**: Here are the first rows of the demo dataset after processing.
                """)
                st.dataframe(df.head())

            with analysis_tab2:
                st.subheader("☁️ Word Cloud")
                st.markdown("""
                **Word Cloud**: Visualization of the most frequent words in the demo dataset.
                The more frequent a word is, the larger it appears in the cloud.
                """)
                text = " ".join(df["clean_text"])
                plot_wordcloud(text)
                
                st.subheader("📊 Word Frequency")
                st.markdown("**Top 20 most frequent words**:")
                common_df = top_n_words(df["clean_text"])
                plot_word_frequency(common_df)

            with analysis_tab3:
                st.subheader("📈 Sentiment Distribution")
                st.markdown("""
                **Sentiment Analysis**: Distribution of sentiments in the demo dataset.
                This visualization shows you the proportion of positive, negative and neutral texts.
                """)
                plot_sentiment_distribution(df)

            with analysis_tab4:
                st.subheader("📅 Temporal Analysis")
                st.markdown("""
                **Sentiment evolution over time**: How do sentiments evolve over time?
                This analysis requires a 'date' column in the dataset.
                """)
                if "date" in df.columns:
                    trend = sentiment_over_time(df)
                    plot_sentiment_over_time(trend)
                else:
                    st.info("ℹ️ No 'date' column found. Temporal analysis is not available.")

            with analysis_tab5:
                st.subheader("📅 Sentiment by Period")
                st.markdown("""
                **Sentiment by time of day**: Analysis of sentiment patterns by hour.
                This analysis requires a 'Time of Tweet' column in the dataset.
                """)
                if "Time of Tweet" in df.columns:
                    period_stats = sentiment_by_period(df)
                    plot_sentiment_by_period(period_stats)
                else:
                    st.info("ℹ️ No 'Time of Tweet' column found. Period analysis is not available.")

            # Global Dashboard
            st.markdown("---")
            st.subheader("📊 Global Dashboard")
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
            
            # Add button to reset analysis
            if st.button("🔄 Reset Analysis", key="demo_reset_analysis"):
                st.session_state.demo_analysis_started = False
                st.rerun()

# Single Text Analysis Tab
with tab4:
    st.header("✍️ Single Text Analysis")
    st.markdown("""
    **Analyze a single text** and follow the process step by step.
    This feature allows you to understand how sentiment analysis works 
    by visualizing each step of text processing.
    """)
    
    uploaded_file = None
    text_column = "text"
    word_filter = ""
    
    # Get sample texts for the selected language
    from modules.step_analysis import get_sample_texts
    sample_texts = get_sample_texts(lang)
    
    # Sample text buttons
    st.markdown("---")
    st.subheader("🎯 Sample Texts")
    st.write("**Try these sample texts to understand the process:**")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("😊 Positive", help="Try a text with positive sentiment", key="btn_positive"):
            st.session_state.sample_text = sample_texts["Positive"]
    
    with col2:
        if st.button("😞 Negative", help="Try a text with negative sentiment", key="btn_negative"):
            st.session_state.sample_text = sample_texts["Negative"]
    
    with col3:
        if st.button("😐 Neutral", help="Try a text with neutral sentiment", key="btn_neutral"):
            st.session_state.sample_text = sample_texts["Neutral"]
    
    with col4:
        if st.button("🤔 Complex", help="Try a text with complex sentiment", key="btn_complex"):
            st.session_state.sample_text = sample_texts["Complex"]
    
    # Text input
    st.markdown("---")
    st.subheader("✍️ Enter Your Text")
    user_text = st.text_area(
        "Enter your text to analyze:",
        placeholder="Type or paste your text here...",
        height=150,
        value=st.session_state.get('sample_text', ''),
        help="The text will be analyzed step by step to show you the complete process",
        key="single_text_input"
    )
    
    # Clear the sample text after using it
    if 'sample_text' in st.session_state:
        del st.session_state.sample_text
    
    if user_text.strip():
        # Analyze the text step by step
        analysis_result = analyze_text_step_by_step(
            user_text, 
            lang=lang, 
            lemmatize=lemmatize, 
            sentiment_method=sentiment_method
        )
        
        if analysis_result:
            display_step_by_step_analysis(analysis_result, lang)
    else:
        st.info("👆 Please enter some text above or try one of the sample texts to see the step-by-step analysis process!")

# Advanced Analytics Tab
with tab5:
    st.header("📊 Advanced Analytics")
    st.markdown("""
    **Advanced analysis** and comparisons between different sentiment analysis methods.
    This section allows you to explore more complex visualizations and in-depth insights.
    """)
    
    st.info("🚧 This feature will be available soon!")
    st.markdown("""
    **Planned features:**
    - VADER vs TextBlob comparison
    - Correlation analysis between methods
    - Export results in different formats
    - Advanced visualizations (heatmaps, treemaps)
    - Advanced temporal trend analysis
    """)

# Help & FAQ Tab
with tab6:
    st.header("❓ Help & FAQ")
    st.markdown("""
    **Help center** and frequently asked questions to help you use the application effectively.
    """)
    
    # FAQ Section
    with st.expander("🤔 What is sentiment analysis?", expanded=True):
        st.markdown("""
        Sentiment analysis is a natural language processing technique that automatically determines 
        the emotional opinion expressed in a text. It generally classifies texts as positive, 
        negative or neutral.
        
        **Examples:**
        - "I love this product!" → **Positive** (+0.8)
        - "This service is terrible" → **Negative** (-0.7)
        - "The weather is okay" → **Neutral** (0.0)
        """)
    
    with st.expander("🔧 Which method to choose: VADER or TextBlob?"):
        st.markdown("""
        **VADER (recommended):**
        - Better for social media and short texts
        - Handles emojis, capitals, punctuation better
        - More accurate for modern texts
        
        **TextBlob:**
        - Simpler and faster
        - Good for long and formal texts
        - Less precise on nuances
        """)
    
    with st.expander("📊 How to interpret sentiment scores?"):
        st.markdown("""
        **Score scale:**
        - **+1.0**: Very positive (ex: "I love it!")
        - **+0.5**: Positive (ex: "It's good")
        - **0.0**: Neutral (ex: "It's okay")
        - **-0.5**: Negative (ex: "It's bad")
        - **-1.0**: Very negative (ex: "I hate it!")
        
        **Classification thresholds:**
        - Score > 0.05 → Positive
        - Score between -0.05 and 0.05 → Neutral
        - Score < -0.05 → Negative
        """)
    
    with st.expander("🚀 Tips for better results"):
        st.markdown("""
        **Data preparation:**
        - Use texts in English or French
        - Avoid texts that are too short (< 3 words)
        - Clean data before analysis
        
        **Performance:**
        - Enable sampling for large datasets
        - Disable lemmatization for more speed
        - Use VADER for social media texts
        """)
    
    with st.expander("❌ Common problems and solutions"):
        st.markdown("""
        **Problem:** "Column 'text' not found"
        - **Solution:** Check the column name in your CSV
        
        **Problem:** "No data found"
        - **Solution:** Check your word filter or disable it
        
        **Problem:** "Very slow processing"
        - **Solution:** Enable sampling or reduce dataset size
        """)
    
    # Contact info
    st.markdown("---")
    st.header("📞 Need additional help?")
    st.markdown("""
    If you can't find the answer to your question, feel free to contact me:
    - 📧 **Email**: [ahmed.benmoussa.pro@gmail.com](mailto:ahmed.benmoussa.pro@gmail.com)
    - 🔗 **LinkedIn**: [linkedin.com/in/ahmed-benmoussa](https://www.linkedin.com/in/ahmed-ben-moussa/)
    - 🐙 **GitHub**: [github.com/ahmed-benmoussa](https://github.com/ahmed14789)
    """)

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

# Analysis logic for Upload and Demo tabs
def run_analysis(uploaded_file, text_column, word_filter, sample_size=None):
    """Run the complete analysis pipeline"""
    if not uploaded_file:
        return None
    
    # Load data with caching and optional sampling
    with st.spinner("📊 Loading data..."):
        df = load_and_process_data(uploaded_file, text_column, sample_size)

    # Validate that the specified text column exists
    if text_column not in df.columns:
        st.error(f"❌ Column '{text_column}' not found in the uploaded file.")
        st.write("Available columns:", list(df.columns))
        return None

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
            return None
        else:
            st.success(f"✅ Filtered to {len(df)} rows containing the word '{word_filter}'")

    return df

# Add analysis to Upload Dataset tab
if uploaded_file:
    # Add a button to start analysis
    if st.button("🚀 Start Analysis", key="upload_start_analysis"):
        st.session_state.upload_analysis_started = True
    
    # Run analysis if file is uploaded and analysis is started
    if st.session_state.get('upload_analysis_started', False):
        df = run_analysis(uploaded_file, text_column, word_filter, sample_size)
        
        if df is not None:
            # Analysis tabs
            analysis_tab1, analysis_tab2, analysis_tab3, analysis_tab4, analysis_tab5 = st.tabs([
                "📋 Data", "☁️ Word Cloud", "📈 Sentiment", "📅 Temporal Analysis", "📅 Sentiment by Period"
            ])

            with analysis_tab1:
                st.subheader("📋 Dataset Overview")
                st.markdown("""
                **Overview of your data**: Here are the first rows of your dataset after processing.
                You can see the original text, cleaned text and sentiment scores.
                """)
                st.dataframe(df.head())

            with analysis_tab2:
                st.subheader("☁️ Word Cloud")
                st.markdown("""
                **Word Cloud**: Visualization of the most frequent words in your dataset.
                The more frequent a word is, the larger it appears in the cloud.
                """)
                text = " ".join(df["clean_text"])
                plot_wordcloud(text)
                
                st.subheader("📊 Word Frequency")
                st.markdown("**Top 20 most frequent words**:")
                common_df = top_n_words(df["clean_text"])
                plot_word_frequency(common_df)

            with analysis_tab3:
                st.subheader("📈 Sentiment Distribution")
                st.markdown("""
                **Sentiment Analysis**: Distribution of sentiments in your dataset.
                This visualization shows you the proportion of positive, negative and neutral texts.
                """)
                plot_sentiment_distribution(df)

            with analysis_tab4:
                st.subheader("📅 Temporal Analysis")
                st.markdown("""
                **Sentiment evolution over time**: How do sentiments evolve over time?
                This analysis requires a 'date' column in your dataset.
                """)
                if "date" in df.columns:
                    trend = sentiment_over_time(df)
                    plot_sentiment_over_time(trend)
                else:
                    st.info("ℹ️ No 'date' column found. Temporal analysis is not available.")

            with analysis_tab5:
                st.subheader("📅 Sentiment by Period")
                st.markdown("""
                **Sentiment by time of day**: Analysis of sentiment patterns by hour.
                This analysis requires a 'Time of Tweet' column in your dataset.
                """)
                if "Time of Tweet" in df.columns:
                    period_stats = sentiment_by_period(df)
                    plot_sentiment_by_period(period_stats)
                else:
                    st.info("ℹ️ No 'Time of Tweet' column found. Period analysis is not available.")

            # Global Dashboard
            st.markdown("---")
            st.subheader("📊 Global Dashboard")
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
            
            # Add button to reset analysis
            if st.button("🔄 Reset Analysis", key="upload_reset_analysis"):
                st.session_state.upload_analysis_started = False
                st.rerun()