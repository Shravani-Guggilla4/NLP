import streamlit as st
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

# Set up Streamlit
st.set_page_config(page_title="IMDB Sentiment Analyzer", layout="centered")
st.title("🎬 IMDB Sentiment Analysis App")
st.write("Enter a movie review below to predict if it's **Positive** or **Negative**.")

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("IMDB Dataset.csv")
    return df

# Text preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Train model (cache to avoid re-training every run)
@st.cache_resource
def train_model():
    df = load_data()
    df['cleaned_review'] = df['review'].apply(preprocess_text)
    vectorizer = CountVectorizer(binary=True)
    X = vectorizer.fit_transform(df['cleaned_review'])
    y = df['sentiment'].apply(lambda x: 1 if x == 'positive' else 0)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    return model, vectorizer

# Load model and vectorizer
model, vectorizer = train_model()

# Input box
user_review = st.text_area("Enter your movie review:", height=150)

# Predict button
if st.button("Analyze Sentiment"):
    if user_review.strip() == "":
        st.warning("⚠️ Please enter a review first.")
    else:
        cleaned_review = preprocess_text(user_review)
        vectorized_review = vectorizer.transform([cleaned_review])
        prediction = model.predict(vectorized_review)[0]
        sentiment = "🌟 Positive" if prediction == 1 else "💔 Negative"
        st.success(f"Predicted Sentiment: **{sentiment}**")
