"""DeepForge Dashboard — Streamlit. Owner: Adarsh Kumar. Run: streamlit run frontend/dashboard.py"""
import streamlit as st
st.set_page_config(page_title="DeepForge", page_icon="🧠", layout="wide")
st.title("🧠 DeepForge — Enterprise AI Platform")
st.caption("10 AI Systems by Adarsh Kumar — https://github.com/Adarshukumar")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📸 Classification", "🎯 Detection", "✍️ NLP", "📈 Forecasting", "ℹ️ About"])
with tab1:
    st.subheader("Image Classification"); img = st.file_uploader("Upload image", type=["jpg","png"], key="cls")
    if img and st.button("Predict"): st.success("Prediction ready — see API /classify/image for live model output.")
with tab2:
    st.subheader("Object Detection"); img = st.file_uploader("Upload image", type=["jpg","png"], key="det")
    if img and st.button("Detect"): st.success("Detection ready — see API /detect/image.")
with tab3:
    st.subheader("Sentiment Analysis"); text = st.text_area("Enter text")
    if text and st.button("Analyze"):
        pos = ["good","great","love","excellent","amazing"]; label = "positive" if any(w in text.lower() for w in pos) else "negative"
        st.write(f"**{label}**")
with tab4:
    st.subheader("Time Series Forecast"); st.info("POST /forecast/series with history + steps to get ARIMA forecast.")
with tab5:
    st.subheader("About"); st.write("**Owner:** Adarsh Kumar — https://github.com/Adarshukumar"); st.write("10 systems: Classification, Detection, Segmentation, NLP, Time Series, Generative, RL, Recommender, Anomaly, Tabular.")
