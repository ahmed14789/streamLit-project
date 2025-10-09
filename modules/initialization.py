import nltk
import os
import ssl

def download_nltk_data():
    """Download required NLTK data if not already present."""
    try:
        # Create a default SSL context to avoid certificate issues
        try:
            _create_unverified_https_context = ssl._create_unverified_context
        except AttributeError:
            pass
        else:
            ssl._create_default_https_context = _create_unverified_https_context
        
        # List of required NLTK data
        required_data = [
            'stopwords',
            'wordnet', 
            'omw-1.4',
            'averaged_perceptron_tagger_eng',
            'vader_lexicon'
        ]
        
        # Download each required dataset only if not already present
        for data in required_data:
            try:
                nltk.data.find(f'corpora/{data}')
            except LookupError:
                nltk.download(data, quiet=True)
                
    except Exception as e:
        print(f"Warning: Could not download NLTK data: {e}")
        # Continue anyway - the app might still work with some features disabled

# Run the initialization
download_nltk_data()