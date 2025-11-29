import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

st.title("Restaurant Recommendation App")

df = pd.read_csv("Dataset.csv")

st.write("### Dataset Preview")
st.write(df.head())

if "features" not in df.columns:
    df["features"] = df["Restaurant Name"].astype(str) + " " + df["Cuisines"].astype(str) + " " + df["City"].astype(str)

vect = TfidfVectorizer()
feature_matrix = vect.fit_transform(df["features"].astype(str))

knn = NearestNeighbors(n_neighbors=6, metric="cosine")
knn.fit(feature_matrix)

name = st.text_input("Enter restaurant name")

if st.button("Recommend"):
    matches = df[df["Restaurant Name"].str.contains(name, case=False, na=False)]
    if matches.empty:
        st.error("Restaurant not found.")
    else:
        idx = matches.index[0]
        distances, indices = knn.kneighbors(feature_matrix[idx])
        similarities = 1 - distances.flatten()
        rec_idx = indices.flatten()[1:6]
        rec_sim = similarities[1:6]
        cols = [c for c in ["Restaurant Name", "Cuisines", "City", "cost_bucket"] if c in df.columns]
        result = df.loc[rec_idx, cols].copy()
        result["Similarity"] = rec_sim
        st.write("### Recommendations")
        st.write(result.reset_index(drop=True))
