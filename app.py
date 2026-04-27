import streamlit as st
import pickle
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="OTT Show Predictor", page_icon="🎬", layout="centered")

# Load model
with open("model.pkl", "rb") as f:
    model, le_genre, le_country, genres, countries = pickle.load(f)

st.title("🎬 OTT Show Success Predictor")
st.markdown("Fill in the details below to predict if a show will be a hit!")

# --- Input form ---
col1, col2 = st.columns(2)

with col1:
    show_type = st.selectbox("Type", ["Movie", "TV Show"])
    genre = st.selectbox("Genre", sorted(genres))
    runtime = st.slider("Runtime (minutes / seasons)", 10, 200, 90)

with col2:
    country = st.selectbox("Country", sorted(countries))
    cast_score = st.slider("Cast popularity score (1–10)", 1, 10, 5)

# --- Predict ---
if st.button("Predict Success", type="primary"):
    is_movie = 1 if show_type == "Movie" else 0

    try:
        genre_enc = le_genre.transform([genre])[0]
        country_enc = le_country.transform([country])[0]
    except:
        genre_enc, country_enc = 0, 0

    X_input = np.array([[is_movie, runtime, genre_enc, country_enc]])
    prob = model.predict_proba(X_input)[0]
    prediction = model.predict(X_input)[0]

    st.divider()

    if prediction == 1:
        st.success(f"✅ Predicted: HIT — {prob[1]*100:.1f}% confidence")
    else:
        st.error(f"❌ Predicted: FLOP — {prob[0]*100:.1f}% confidence")

    # --- Feature importance chart ---
    importances = model.feature_importances_
    feature_names = ["Type", "Runtime", "Genre", "Country"]

    fig = go.Figure(go.Bar(
        x=importances,
        y=feature_names,
        orientation="h",
        marker_color=["#7F77DD", "#1D9E75", "#D85A30", "#378ADD"]
    ))
    fig.update_layout(
        title="What influenced this prediction?",
        xaxis_title="Importance",
        height=300,
        margin=dict(l=10, r=10, t=40, b=10)
    )
    st.plotly_chart(fig, use_container_width=True)