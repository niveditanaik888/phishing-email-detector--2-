import streamlit as st
import pickle

with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

st.title("📧 Phishing Email Detector")

email_input = st.text_area("Paste an email below to check if it's phishing or legitimate:")

if st.button("Check for Phishing"):
    if email_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        email_vec = vectorizer.transform([email_input])
        prediction = model.predict(email_vec)[0]
        st.write(f"🛡️ This email is **{prediction.upper()}**.")
