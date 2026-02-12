import streamlit as st
import requests
import time

st.set_page_config(page_title="Detection", layout="centered")
st.title("🚨 Real-Time Detection Dashboard")

API_URL = "http://127.0.0.1:5000/predict"
HEADERS = {"x-api-key": "iot123"}

placeholder = st.empty()

while True:
    try:
        response = requests.get(API_URL, headers=HEADERS).json()

        with placeholder.container():
            st.subheader("Live Prediction")
            if response["prediction"] == "Normal Traffic":
                st.success("✅ Normal Traffic")
            else:
                st.error("🚨 Attack")

            st.json(response["features"])

        time.sleep(5)

    except Exception as e:
        st.error("Waiting for API...")
        time.sleep(5)
