import os
import streamlit as st
import joblib
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Music Recommender")
st.title("Spotify Music Recommender")
st.write("Select a song to find similar tracks based on audio features.")

REPO = "selimyildirim18/music-genres"

@st.cache_resource
def load_data():
    try:
        model_path = hf_hub_download(repo_id=REPO, filename="kmeans_model.pkl")
        scaler_path = hf_hub_download(repo_id=REPO, filename="scaler.pkl")
        features_path = hf_hub_download(repo_id=REPO, filename="features.pkl")
        csv_path = hf_hub_download(repo_id=REPO, filename="spotify_clustered.csv")

        kmeans = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        features = joblib.load(features_path)
        data = pd.read_csv(csv_path)

        return kmeans, scaler, features, data
    except Exception as e:
        st.error(f"Model yuklenemedi: {e}")
        return None, None, None, None

with st.spinner("Loading model and data..."):
    kmeans, scaler, features, data = load_data()

if data is not None:
    tab1, tab2 = st.tabs(["Song Recommender", "Predict My Segment"])

    with tab1:
        songs = sorted(data["Title"].unique().tolist())
        sel_song = st.selectbox("Select a Song", songs)
        n_rec = st.slider("Number of Recommendations", 3, 15, 5)

        if st.button("Find Similar Songs"):
            c_label = data.loc[
                data["Title"] == sel_song, "Music Segment Label"
            ].iloc[0]

            s_info = data[data["Title"] == sel_song].iloc[0]

            st.subheader("Selected Song")
            col1, col2, col3 = st.columns(3)
            col1.metric("Artist", s_info["Artist"])
            col2.metric("Genre", s_info["Top Genre"])
            col3.metric("Segment", c_label)

            candidates = data[
                (data["Music Segment Label"] == c_label) &
                (data["Title"] != sel_song)
            ]

            recs = candidates.sample(
                min(n_rec, len(candidates)),
                random_state=42
            )[["Title", "Artist", "Top Genre", "Year"] + features]

            st.subheader(f"{n_rec} Similar Songs")
            st.dataframe(
                recs[["Title", "Artist", "Top Genre", "Year"]].reset_index(drop=True),
                use_container_width=True
            )

            st.subheader("Audio Feature Comparison")
            sel_feat = data[data["Title"] == sel_song][features].iloc[0]
            c_avg = data[data["Music Segment Label"] == c_label][features].mean()

            cmp_df = pd.DataFrame({
                "Feature": features,
                "Selected Song": sel_feat.values,
                "Cluster Average": c_avg.values
            })
            st.dataframe(cmp_df.round(2), use_container_width=True)

    with tab2:
        st.write("Enter audio features to find which music segment you belong to.")

        col1, col2 = st.columns(2)
        with col1:
            bpm = st.number_input("BPM", 50, 220, 120)
            energy = st.slider("Energy", 0, 100, 50)
            dance = st.slider("Danceability", 0, 100, 50)
            loudness = st.number_input("Loudness (dB)", -60, 0, -10)

        with col2:
            liveness = st.slider("Liveness", 0, 100, 15)
            valence = st.slider("Valence", 0, 100, 50)
            acoustic = st.slider("Acousticness", 0, 100, 30)
            speech = st.slider("Speechiness", 0, 100, 10)

        if st.button("Find My Segment"):
            in_df = pd.DataFrame([[
                bpm, energy, dance, loudness,
                liveness, valence, acoustic, speech
            ]], columns=features)

            in_scaled = scaler.transform(in_df)
            c_id = kmeans.predict(in_scaled)[0]
            c_label = f"Cluster {c_id + 1}"

            st.success(f"You belong to **{c_label}**!")

            c_songs = data[data["Music Segment Label"] == c_label]
            st.subheader(f"Sample Songs from {c_label}")
            sample = c_songs.sample(min(5, len(c_songs)), random_state=42)
            st.dataframe(
                sample[["Title", "Artist", "Top Genre", "Year"]].reset_index(drop=True),
                use_container_width=True
            )
