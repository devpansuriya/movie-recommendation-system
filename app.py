import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommender", layout="centered")

st.title("Movie Recommendation System")
st.write("Select a movie from the dropdown below to get content-based recommendations.")

@st.cache_data
def load_model():
    df = pd.read_csv("movies_recommendation_cleaned.csv")
    tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(df["clean_text"])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(df.index, index=df["title"]).drop_duplicates()
    return df, cosine_sim, indices

df, cosine_sim, indices = load_model()

selected_movie = st.selectbox("Choose a movie:", df["title"].tolist())
top_n = st.slider("Number of recommendations:", min_value=1, max_value=10, value=5)

if st.button("Get Recommendations"):
    idx = indices[selected_movie]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n + 1]

    st.subheader(f"Top {top_n} Movies Similar to '{selected_movie}':")

    for rank, (movie_idx, score) in enumerate(sim_scores, start=1):
        rec_movie = df.iloc[movie_idx]
        with st.container(border=True):
            st.markdown(f"**{rank}. {rec_movie['title']}** — *{rec_movie['genre']}*")
            st.caption(f"Similarity Score: {score:.4f}")
            st.write(rec_movie["overview"])