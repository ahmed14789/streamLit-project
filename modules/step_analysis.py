import streamlit as st
import pandas as pd
import re
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from textblob import TextBlob
from nltk.sentiment import SentimentIntensityAnalyzer
from modules.analysis import analyze_word_sentiments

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

def analyze_text_step_by_step(text, lang='english', lemmatize=True, sentiment_method='vader'):
    """
    Analyze text step by step and return detailed results for visualization.
    """
    if not text.strip():
        return None
    
    # Initialize sentiment analyzer
    if sentiment_method == 'vader':
        sia = SentimentIntensityAnalyzer()
    else:
        sia = None
    
    # Step 1: Raw text
    raw_text = text.strip()
    
    # Step 2: Basic cleaning
    cleaned_text = raw_text.lower()
    cleaned_text = re.sub(r"http\S+|www\.\S+", " ", cleaned_text)
    cleaned_text = re.sub(r"@\w+", " ", cleaned_text)
    cleaned_text = re.sub(r"#", " ", cleaned_text)
    cleaned_text = re.sub(r"[^\w\s]", " ", cleaned_text)
    cleaned_text = re.sub(r"\d+", " ", cleaned_text)
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()
    
    # Step 3: Tokenization
    tokens = cleaned_text.split()
    
    # Step 4: Stopword removal
    stopwords_set = set(stopwords.words(lang)) if lang in ['english', 'french'] else set()
    filtered_tokens = [w for w in tokens if w not in stopwords_set and len(w) > 1]
    
    # Step 5: Lemmatization (if enabled)
    if lemmatize and filtered_tokens:
        pos_tags = pos_tag(filtered_tokens)
        lemmatized_tokens = [LEMMATIZER.lemmatize(w, _nltk_pos_to_wordnet_pos(p)) for w, p in pos_tags]
    else:
        lemmatized_tokens = filtered_tokens
    
    # Step 6: Final clean text
    final_text = " ".join(lemmatized_tokens)
    
    # Step 7: Sentiment analysis
    if sentiment_method == 'vader':
        sentiment_scores = sia.polarity_scores(final_text)
        sentiment_score = sentiment_scores['compound']
        sentiment_label = "Positive" if sentiment_score > 0.05 else "Negative" if sentiment_score < -0.05 else "Neutral"
    else:
        blob = TextBlob(final_text)
        sentiment_score = blob.sentiment.polarity
        sentiment_label = "Positive" if sentiment_score > 0.05 else "Negative" if sentiment_score < -0.05 else "Neutral"
    
    # Word-level sentiment analysis
    word_sentiments = analyze_word_sentiments(final_text, sentiment_method)
    
    return {
        'raw_text': raw_text,
        'cleaned_text': cleaned_text,
        'tokens': tokens,
        'filtered_tokens': filtered_tokens,
        'lemmatized_tokens': lemmatized_tokens,
        'final_text': final_text,
        'sentiment_score': sentiment_score,
        'sentiment_label': sentiment_label,
        'sentiment_scores': sentiment_scores if sentiment_method == 'vader' else None,
        'word_sentiments': word_sentiments
    }

def get_sample_texts(lang='english'):
    """Get sample texts for different languages."""
    sample_texts = {
        'english': {
            "Positive": "I absolutely love this new product! It's amazing and exceeded all my expectations! 😍",
            "Negative": "This is terrible! Worst purchase ever. Complete waste of money and time.",
            "Neutral": "The weather is okay today. Nothing special but not bad either.",
            "Complex": "I'm not sure if I like this product. It has some good features but also some problems. Overall, it's acceptable but could be better."
        },
        'french': {
            "Positive": "J'adore ce nouveau produit ! Il est incroyable et dépasse toutes mes attentes ! 😍",
            "Negative": "C'est terrible ! Le pire achat de ma vie. Un gaspillage complet d'argent et de temps.",
            "Neutral": "Le temps est correct aujourd'hui. Rien de spécial mais pas mal non plus.",
            "Complex": "Je ne suis pas sûr d'aimer ce produit. Il a de bonnes fonctionnalités mais aussi des problèmes. Dans l'ensemble, c'est acceptable mais pourrait être mieux."
        }
    }
    return sample_texts.get(lang, sample_texts['english'])

def display_step_by_step_analysis(analysis_result, lang='english'):
    """Display the step-by-step analysis in an interactive format."""
    if not analysis_result:
        st.warning("Please enter some text to analyze.")
        return
    
    st.subheader("🔍 Step-by-Step Text Analysis")
    
    # Step 1: Raw Text
    with st.expander("📝 Step 1: Raw Text", expanded=True):
        st.code(analysis_result['raw_text'], language=None)
        st.info(f"**Length:** {len(analysis_result['raw_text'])} characters")
    
    # Step 2: Basic Cleaning
    with st.expander("🧹 Step 2: Basic Cleaning (lowercase, remove URLs, mentions, special chars)"):
        st.code(analysis_result['cleaned_text'], language=None)
        st.info(f"**Length:** {len(analysis_result['cleaned_text'])} characters")
    
    # Step 3: Tokenization
    with st.expander("🔤 Step 3: Tokenization (split into words)"):
        st.code(" ".join(analysis_result['tokens']), language=None)
        st.info(f"**Number of tokens:** {len(analysis_result['tokens'])}")
        st.write("**Individual tokens:**")
        for i, token in enumerate(analysis_result['tokens']):
            st.write(f"{i+1}. `{token}`")
    
    # Step 4: Stopword Removal
    with st.expander("🚫 Step 4: Stopword Removal"):
        removed_stopwords = [w for w in analysis_result['tokens'] if w not in analysis_result['filtered_tokens']]
        st.write("**Removed stopwords:**")
        if removed_stopwords:
            st.write(", ".join([f"`{w}`" for w in removed_stopwords]))
        else:
            st.write("No stopwords found")
        
        st.write("**Remaining tokens:**")
        st.code(" ".join(analysis_result['filtered_tokens']), language=None)
        st.info(f"**Number of tokens after stopword removal:** {len(analysis_result['filtered_tokens'])}")
    
    # Step 5: Lemmatization
    with st.expander("🔧 Step 5: Lemmatization (reduce words to root form)"):
        if analysis_result['lemmatized_tokens'] != analysis_result['filtered_tokens']:
            st.write("**Changes made:**")
            for original, lemmatized in zip(analysis_result['filtered_tokens'], analysis_result['lemmatized_tokens']):
                if original != lemmatized:
                    st.write(f"`{original}` → `{lemmatized}`")
        else:
            st.write("No lemmatization changes needed")
        
        st.write("**Final tokens:**")
        st.code(" ".join(analysis_result['lemmatized_tokens']), language=None)
        st.info(f"**Number of final tokens:** {len(analysis_result['lemmatized_tokens'])}")
    
    # Step 6: Final Clean Text
    with st.expander("✨ Step 6: Final Clean Text"):
        st.code(analysis_result['final_text'], language=None)
        st.info(f"**Final length:** {len(analysis_result['final_text'])} characters")
    
    # Step 7: Sentiment Analysis
    with st.expander("📊 Step 7: Sentiment Analysis", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Sentiment Score", f"{analysis_result['sentiment_score']:.3f}")
            st.metric("Sentiment Label", analysis_result['sentiment_label'])
        
        with col2:
            if analysis_result['sentiment_scores']:
                st.write("**VADER Scores:**")
                st.write(f"- Positive: {analysis_result['sentiment_scores']['pos']:.3f}")
                st.write(f"- Negative: {analysis_result['sentiment_scores']['neg']:.3f}")
                st.write(f"- Neutral: {analysis_result['sentiment_scores']['neu']:.3f}")
                st.write(f"- Compound: {analysis_result['sentiment_scores']['compound']:.3f}")
        
        # Visual sentiment indicator
        score = analysis_result['sentiment_score']
        if score > 0.05:
            st.success("😊 Positive sentiment detected")
        elif score < -0.05:
            st.error("😞 Negative sentiment detected")
        else:
            st.info("😐 Neutral sentiment detected")
        
        # Word-level sentiment analysis
        if not analysis_result['word_sentiments'].empty:
            st.markdown("---")
            st.subheader("🔤 Word-Level Sentiment Analysis")
            st.write("**Individual word sentiments (CSS gradient background colors):**")
            
            # Add gradient legend with colored backgrounds
            st.markdown("""
            **Gradient Legend:**
            """)
            
            # Create colored legend items
            legend_html = """
            <div style="display: flex; flex-wrap: wrap; gap: 10px; margin: 10px 0; padding-bottom: 30px;">
                <div style="background-color: rgb(255,0,0); color: white; padding: 8px 12px; border-radius: 6px; font-weight: bold;">
                    Very Negative (-1.0 to -0.5)
                </div>
                <div style="background-color: rgb(255,165,0); color: white; padding: 8px 12px; border-radius: 6px; font-weight: bold;">
                    Negative (-0.5 to -0.1)
                </div>
                <div style="background-color: rgb(128,128,128); color: white; padding: 8px 12px; border-radius: 6px; font-weight: bold;">
                    Neutral (-0.1 to 0.1)
                </div>
                <div style="background-color: rgb(144,238,144); color: black; padding: 8px 12px; border-radius: 6px; font-weight: bold;">
                    Positive (0.1 to 0.5)
                </div>
                <div style="background-color: rgb(0,255,0); color: white; padding: 8px 12px; border-radius: 6px; font-weight: bold;">
                    Very Positive (0.5 to 1.0)
                </div>
            </div>
            """
            st.markdown(legend_html, unsafe_allow_html=True)

            words_per_row = 6
            word_df = analysis_result['word_sentiments']

            # Déterminer la colonne de score
            score_col = 'compound_score' if 'compound_score' in word_df.columns else 'polarity'

            # Fonction de conversion score → couleur CSS (dégradé rouge → gris → vert)
            def score_to_css_color(score):
                # Clamp score between -1 and 1
                score = max(-1, min(1, score))
                
                # Handle neutral scores (-0.1 to 0.1) with gray
                if -0.1 <= score <= 0.1:
                    return "rgb(128,128,128)"  # Gray for neutral
                
                # Convert score to ratio [0, 1] where -1→0, 1→1
                # Skip the neutral range
                if score < -0.1:
                    # Negative scores: -1 to -0.1 → 0 to 0.45
                    ratio = (score + 1) / 0.9  # Map -1 to -0.1 → 0 to 1
                    # Red to Orange gradient
                    r = 255
                    g = int(165 * ratio)  # 0 to 165 (orange)
                    b = 0
                else:
                    # Positive scores: 0.1 to 1 → 0.55 to 1
                    ratio = (score - 0.1) / 0.9  # Map 0.1 to 1 → 0 to 1
                    # Orange to Green gradient
                    r = int(255 * (1 - ratio))  # 255 to 0
                    g = int(165 + 90 * ratio)   # 165 to 255
                    b = 0
                
                return f"rgb({r},{g},{b})"

            # Affichage en grille avec couleurs CSS
            for i in range(0, len(word_df), words_per_row):
                cols = st.columns(words_per_row)
                for j, col in enumerate(cols):
                    if i + j < len(word_df):
                        word_data = word_df.iloc[i + j]
                        word = word_data['word']
                        score = word_data[score_col]
                        bg_color = score_to_css_color(score)

                        with col:
                            # Utiliser CSS pur pour le gradient de couleurs de fond
                            html = f"""
                            <div style="
                                text-align: center; 
                                padding: 10px; 
                                margin: 3px; 
                                border-radius: 8px; 
                                background-color: {bg_color};
                                color: white;
                                font-weight: bold;
                                font-size: 1.1em;
                                text-shadow: 1px 1px 2px rgba(0,0,0,0.5);
                                box-shadow: 0 2px 4px rgba(0,0,0,0.2);
                            ">
                                {word}
                                <br>
                                <span style="font-size: 0.8em; opacity: 0.9;">({score:.3f})</span>
                            </div>
                            """
                            st.markdown(html, unsafe_allow_html=True)

            # Tableau détaillé des scores
            st.markdown("**Detailed word sentiment scores:**")
            display_df = word_df.copy()
            if 'compound_score' in display_df.columns:
                display_df = display_df[['word', 'positive_score', 'negative_score', 'neutral_score', 'compound_score', 'sentiment']]
                display_df.columns = ['Word', 'Positive', 'Negative', 'Neutral', 'Compound', 'Sentiment']
            else:
                display_df = display_df[['word', 'polarity', 'subjectivity', 'sentiment']]
                display_df.columns = ['Word', 'Polarity', 'Subjectivity', 'Sentiment']
            numeric_cols = display_df.select_dtypes(include=['float64']).columns
            display_df[numeric_cols] = display_df[numeric_cols].round(3)
            st.dataframe(display_df, width="stretch")

def get_demo_datasets():
    """Return available demo datasets."""
    import os
    
    demo_datasets = {}
    
    # Check for test.csv in demo_data folder
    if os.path.exists("demo_data/test.csv"):
        demo_datasets["Sample Tweets"] = "demo_data/test.csv"
    
    # If test.csv not found, create a default
    if not demo_datasets:
        demo_datasets = {
            "No Demo Data Available": None
        }
    
    return demo_datasets
