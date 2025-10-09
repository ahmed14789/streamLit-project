import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

def plot_wordcloud(text):
    wc = WordCloud(width=800, height=400, background_color="white").generate(text)
    fig, ax = plt.subplots()
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

def plot_word_frequency(df):
    fig, ax = plt.subplots()
    sns.barplot(x="count", y="word", data=df, ax=ax)
    st.pyplot(fig)

def plot_sentiment_distribution(df):
    fig, ax = plt.subplots()
    sns.histplot(df["sentiment"], bins=30, kde=True, ax=ax)
    st.pyplot(fig)

def plot_sentiment_over_time(df):
    fig, ax = plt.subplots()
    sns.lineplot(x="date", y="sentiment", data=df, ax=ax)
    plt.xticks(rotation=45)
    st.pyplot(fig)

def plot_sentiment_by_period(df):
    fig, ax1 = plt.subplots()

    sns.barplot(x='Time of Tweet', y='avg_sentiment', data=df, ax=ax1, hue='Time of Tweet', palette='coolwarm', legend=False)
    ax1.set_ylabel('Average Sentiment', color='blue')
    ax1.set_xlabel('Time of Tweet')
    
    ax2 = ax1.twinx()
    sns.lineplot(x='Time of Tweet', y='count', data=df, ax=ax2, color='green', marker='o')
    ax2.set_ylabel('Number of Tweets', color='green')

    st.pyplot(fig)