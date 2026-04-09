import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# 1. Create the dataset
data = {
    'movie_id': [1, 2, 3, 4, 5],
    'title': ['The Dark Knight', 'Avengers: Endgame', 'Toy Story', 'Frozen', 'Inception'],
    'genres': ['Action Thriller', 'Action Sci-Fi', 'Animation Children', 'Animation Children', 'Action Sci-Fi']
}

df = pd.DataFrame(data)

# 2. Convert genres into a matrix of token counts
cv = CountVectorizer()
genre_matrix = cv.fit_transform(df['genres'])

# 3. Calculate Cosine Similarity
similarity = cosine_similarity(genre_matrix)

# --- STREAMLIT UI ---
st.title("Movie Recommendation System")

selected_movie = st.selectbox(
    "Select a movie you liked:",
    df['title'].values
)

if st.button('Recommend'):
    try:
        # Find the index of the movie
        idx = df[df['title'] == selected_movie].index[0]
        
        # Get similarity scores
        distances = similarity[idx]
        
        # Sort movies (getting top 2 recommendations)
        movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:3]
        
        st.write(f"**Because you watched '{selected_movie}', you might like:**")
        for i in movie_list:
            st.success(df.iloc[i[0]].title)
            
    except IndexError:
        st.error("Movie not found in database.")