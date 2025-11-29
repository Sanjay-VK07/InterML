import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
from folium.plugins import HeatMap, MarkerCluster

st.title("UAE Restaurant Location-Based Analysis")

df = pd.read_csv("Dataset.csv")
df_uae = df[df["Country Code"] == 216]

st.subheader("UAE Restaurant Data Preview")
st.dataframe(df_uae.head())

city_states = df_uae.groupby("City").agg({
    "Restaurant Name": "count",
    "Aggregate rating": "mean",
    "Average Cost for two": "mean"
}).rename(columns={"Restaurant Name":"Restaurant_Count"})

st.subheader("City-wise Statistics")
st.dataframe(city_states)

corr_real = df_uae["Aggregate rating"].corr(df_uae["Average Cost for two"])
st.write("### Rating–Cost Correlation:", corr_real)

avg_cost = df_uae["Average Cost for two"].mean()
high_cost = df_uae[df_uae["Average Cost for two"] > avg_cost]
low_cost  = df_uae[df_uae["Average Cost for two"] <= avg_cost]

st.write("### High Cost Restaurant Count:", high_cost.shape[0])
st.write("### Low Cost Restaurant Count:", low_cost.shape[0])

st.subheader("Top 10 Localities in UAE")
st.dataframe(df_uae["Locality"].value_counts().head(10))

st.subheader("Top 10 Localities in Dubai")
st.dataframe(df_uae[df_uae["City"]=="Dubai"]["Locality"].value_counts().head(10))

st.subheader("Top 10 Localities in Abu Dhabi")
st.dataframe(df_uae[df_uae["City"]=="Abu Dhabi"]["Locality"].value_counts().head(10))

coords = df_uae[["Latitude","Longitude"]].dropna().values.tolist()
center = [df_uae["Latitude"].mean(), df_uae["Longitude"].mean()]

st.subheader("UAE Heatmap")
heatmap = folium.Map(location=center, zoom_start=7)
HeatMap(coords, radius=10).add_to(heatmap)
st_folium(heatmap, width=700, height=450)

st.subheader("Restaurant Marker Map")
map2 = folium.Map(location=center, zoom_start=7)
cluster = MarkerCluster().add_to(map2)

for _, r in df_uae.iterrows():
    folium.Marker(
        [r["Latitude"], r["Longitude"]],
        popup=f"{r['Restaurant Name']} | {r['City']} | Rating: {r['Aggregate rating']}"
    ).add_to(cluster)

st_folium(map2, width=700, height=450)
