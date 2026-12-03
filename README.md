# Content-Based Movie Recommendation System
A content-based movie recommendation web application built using **Python**, **Scikit-learn (TF-IDF + Cosine Similarity)**, and **Streamlit**.

## Features
 Preprocesses movie metadata (`genre`, `overview`, `keywords`) by lowercasing, removing punctuation, and filtering stopwords.
 Vectorizes movie content using `TfidfVectorizer` with unigrams and bigrams (`ngram_range=(1, 2)`).
 Ranks similar movies using **Cosine Similarity**.
 Interactive **Streamlit UI** with a movie dropdown, recommendation count slider, and similarity score cards.

## Project Structure
 `app.py` — Streamlit web application
 `movies_recommendation_cleaned.csv` — Preprocessed movie dataset
 `requirements.txt` — Python dependencies
 `README.md` — Project documentation

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt