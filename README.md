# 📊 Text Analysis Dashboard

A comprehensive Streamlit web application for analyzing text sentiment and generating interactive visualizations. This project provides powerful tools for text preprocessing, sentiment analysis, and data visualization with support for multiple languages and analysis methods.

## 🌐 Live Demo

**Deployed Application:** [https://sentiment-analysis-explore.streamlit.app/](https://sentiment-analysis-explore.streamlit.app/)

## ✨ Features

### 🔧 Text Processing
- **Multi-language Support**: English and French text processing
- **Advanced Text Cleaning**: 
  - URL and mention removal
  - Special character filtering
  - Number and stopword removal
  - Optional emoji preservation
- **Intelligent Lemmatization**: POS-tag aware lemmatization using NLTK
- **Customizable Stopwords**: Add custom stopwords for domain-specific analysis
- **Word Filtering**: Filter data by specific words with whole-word matching

### 📈 Sentiment Analysis
- **Multiple Analysis Methods**:
  - VADER (Valence Aware Dictionary and sEntiment Reasoner)
  - TextBlob sentiment analysis
- **Comprehensive Metrics**: Polarity scores, sentiment distribution, and trends

### 📊 Interactive Visualizations
- **Word Cloud Generation**: Visual representation of most frequent terms
- **Word Frequency Analysis**: Bar charts showing top N words
- **Sentiment Distribution**: Histograms and density plots
- **Temporal Analysis**: Sentiment trends over time
- **Period-based Analysis**: Sentiment patterns by time of day

### 🎯 Dashboard Features
- **Multiple Analysis Modes**: Upload your data, try demo datasets, or analyze single text
- **Step-by-Step Text Analysis**: Visual breakdown of text processing pipeline
- **Real-time Processing**: Upload CSV files and get instant analysis
- **Interactive Tabs**: Organized interface with multiple analysis views
- **Global Metrics**: Key statistics and summary information
- **Responsive Design**: Wide layout optimized for data visualization
- **Performance Optimization**: Smart sampling and caching for large datasets
- **Progress Tracking**: Visual progress bars for long-running operations

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/streamLit-project.git
   cd streamLit-project
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venvLit
   ```

3. **Activate the virtual environment**
   
   **Windows:**
   ```bash
   venvLit\Scripts\activate
   ```
   
   **macOS/Linux:**
   ```bash
   source venvLit/bin/activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

6. **Open your browser** and navigate to `http://localhost:8501`

## 📁 Project Structure

```
streamLit-project/
├── app.py                          # Main Streamlit application
├── sentiment_analysis.py           # Standalone sentiment analysis script
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── modules/                        # Core functionality modules
│   ├── analysis.py                 # Sentiment analysis and statistics
│   ├── initialization.py           # NLTK data initialization
│   ├── io_utils.py                 # Input/output utilities
│   ├── text_cleaning.py            # Text preprocessing and cleaning
│   └── visualization.py            # Plotting and visualization functions
├── data/                           # Sample datasets
│   ├── test.csv                    # Test dataset
│   ├── train.csv                   # Training dataset
│   ├── testdata.manual.2009.06.14.csv
│   └── training.1600000.processed.noemoticon.csv
└── venvLit/                        # Virtual environment (excluded from git)
```

## 🔧 Usage

### Data Format Requirements

Your CSV file should contain a column with text data to analyze. You can specify the column name in the sidebar (defaults to `text`). Optional columns include:

- `date`: For temporal analysis (format: YYYY-MM-DD or similar)
- `Time of Tweet`: For period-based analysis (e.g., "morning", "afternoon", "evening")

### Analysis Modes

The application offers three different ways to analyze text data:

#### 📁 **Upload Your Dataset**
- Upload your own CSV files
- Specify custom column names
- Apply word filtering
- Full analysis with all visualization tabs

#### 🎯 **Try Demo Datasets**
- Pre-loaded sample tweets dataset for testing
- Quick way to explore the application
- Includes 10 sample tweets with sentiment labels
- Same analysis capabilities as uploaded data

#### ✍️ **Analyze Single Text**
- Interactive step-by-step text analysis
- Visual breakdown of the processing pipeline
- Educational tool to understand text preprocessing
- Real-time analysis of individual text inputs

### Configuration Options

1. **Language Selection**: Choose between English and French processing
2. **Lemmatization**: Enable/disable intelligent word lemmatization
3. **Sentiment Method**: Select between VADER and TextBlob analysis
4. **Text Column Name**: Specify the name of the column containing text data (defaults to "text")
5. **Word Filter**: Filter data by a specific word (whole word match) - optional
6. **File Upload**: Upload your CSV file through the sidebar

### Analysis Tabs

1. **📋 Data**: Preview of your uploaded dataset
2. **☁️ Word Cloud**: Visual word frequency representation
3. **📈 Sentiment**: Sentiment distribution and statistics
4. **📅 Temporal Analysis**: Sentiment trends over time (requires date column)
5. **📅 Sentiment by Period**: Analysis by time periods (requires Time of Tweet column)

### 🔍 Word Filtering

The word filter feature allows you to focus your analysis on specific content:
- **Whole Word Matching**: Uses regex word boundaries to ensure exact word matches
- **Case Insensitive**: Matches words regardless of case
- **Global Application**: Filter applies to all tabs and calculations
- **Real-time Updates**: All visualizations and metrics update automatically
- **Filter Status**: Shows current filter status and number of matching rows

### ⚡ Performance Optimization

For large datasets (100k+ rows), the app includes several performance features:
- **Smart Sampling**: Automatically suggests sampling for datasets >100k rows
- **Configurable Sample Size**: Choose between 1k-50k rows for analysis
- **Vectorized Operations**: Optimized text cleaning using pandas vectorization
- **Intelligent Caching**: Results are cached to avoid reprocessing
- **Progress Tracking**: Visual progress bars for long operations
- **Performance Tips**: Automatic recommendations for optimal settings

**Recommended Settings for Large Datasets:**
- Enable sampling (10k-20k rows)
- Disable lemmatization for speed
- Use VADER instead of TextBlob for sentiment analysis

### 🔍 Step-by-Step Text Analysis

The single text analysis mode provides an educational breakdown of the text processing pipeline:

1. **Raw Text**: Original input text
2. **Basic Cleaning**: Lowercase, URL removal, special character filtering
3. **Tokenization**: Splitting text into individual words
4. **Stopword Removal**: Filtering out common words
5. **Lemmatization**: Reducing words to their root forms
6. **Final Clean Text**: Processed text ready for analysis
7. **Sentiment Analysis**: Detailed sentiment scoring and classification

Each step shows:
- **Before/After comparison**
- **Token counts and changes**
- **Visual indicators** for sentiment results
- **Interactive expandable sections**

## 🛠️ Technical Details

### Dependencies

- **Streamlit**: Web application framework
- **Pandas**: Data manipulation and analysis
- **NLTK**: Natural language processing
- **TextBlob**: Sentiment analysis
- **Matplotlib/Seaborn**: Data visualization
- **WordCloud**: Word cloud generation

### Key Classes and Functions

- `TextCleaner`: Handles text preprocessing and cleaning
- `SentimentAnalyzer`: Manages sentiment analysis with multiple methods
- `download_nltk_data()`: Automatically downloads required NLTK resources
- Visualization functions: Generate various plots and charts

## 📊 Sample Datasets

The project includes sample datasets for testing:
- **Sample Tweets**: 10 curated tweets with sentiment labels for quick testing
- **Large Twitter Dataset**: Available in the data folder for performance testing

## 🔄 Development

### Adding New Features

1. **New Analysis Methods**: Extend `SentimentAnalyzer` class
2. **Additional Visualizations**: Add functions to `visualization.py`
3. **Text Processing**: Enhance `TextCleaner` class
4. **UI Components**: Modify `app.py` for new interface elements

### Code Organization

- **Modular Design**: Each functionality is separated into its own module
- **Caching**: Streamlit caching for improved performance
- **Error Handling**: Robust error handling for data processing
- **Type Hints**: Full type annotation for better code maintainability

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is open source and available under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- **NLTK**: Natural language processing toolkit
- **Streamlit**: Rapid web app development
- **TextBlob**: Simple sentiment analysis
- **VADER**: Social media sentiment analysis

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/yourusername/streamLit-project/issues) page
2. Create a new issue with detailed description
3. Contact the maintainers

---

**Made with ❤️ using Streamlit and Python**
