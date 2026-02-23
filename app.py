import streamlit as st
import pandas as pd
import numpy as np
import smtplib
from email.mime.text import MIMEText

from sklearn.feature_extraction.text import CountVectorizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(page_title="Customer Review Sentiment Analysis")

st.title("📊 Customer Review Sentiment Analysis")
st.write("Upload a CSV file and get sentiment analysis + email report")

# ----------------------------
# Email function
# ----------------------------
def send_email(summary_text):
    sender = st.secrets["email"]["sender_email"]
    receiver = st.secrets["email"]["receiver_email"]
    server = st.secrets["email"]["smtp_server"]
    port = st.secrets["email"]["smtp_port"]
    username = st.secrets["email"]["smtp_username"]
    password = st.secrets["email"]["smtp_password"]

    msg = MIMEText(summary_text)
    msg["Subject"] = "Customer Review Sentiment Analysis Report"
    msg["From"] = sender
    msg["To"] = receiver

    with smtplib.SMTP(server, port):
        smtp.starttls()
        smtp.login(username, password)
        smtp.sendmail(sender, receiver, msg.as_string())

# ----------------------------
# Upload CSV
# ----------------------------
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    if "review_text" not in df.columns:
        st.error("CSV must contain a column named 'review_text'")
        st.stop()

    reviews = df["review_text"].astype(str)

    # ----------------------------
    # Simple sentiment labeling
    # ----------------------------
    def label_sentiment(text):
        text = text.lower()
        if any(w in text for w in ["good", "excellent", "great", "amazing", "love"]):
            return 2  # Positive
        elif any(w in text for w in ["bad", "poor", "worst", "late", "damaged"]):
            return 0  # Negative
        else:
            return 1  # Neutral

    labels = reviews.apply(label_sentiment)

    # ----------------------------
    # Text → Numbers
    # ----------------------------
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(reviews).toarray()
    y = to_categorical(labels, 3)

    # ----------------------------
    # ANN Model
    # ----------------------------
    model = Sequential([
        Dense(32, activation="relu", input_shape=(X.shape[1],)),
        Dense(3, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(X, y, epochs=5, verbose=0)

    # ----------------------------
    # Predictions
    # ----------------------------
    preds = np.argmax(model.predict(X), axis=1)

    sentiment_map = {
        2: "Positive",
        1: "Neutral",
        0: "Negative"
    }

    df["Predicted_Sentiment"] = [sentiment_map[p] for p in preds]

    # ----------------------------
    # Display results
    # ----------------------------
    st.subheader("📌 Sentiment Results")
    st.dataframe(df[["review_text", "Predicted_Sentiment"]])

    # ----------------------------
    # Summary
    # ----------------------------
    summary = df["Predicted_Sentiment"].value_counts()

    st.subheader("📈 Summary")
    st.bar_chart(summary)

    # ----------------------------
    # Email summary
    # ----------------------------
    summary_text = f"""
Customer Review Sentiment Analysis Report

Total Reviews: {len(df)}

Positive Reviews: {summary.get('Positive', 0)}
Neutral Reviews: {summary.get('Neutral', 0)}
Negative Reviews: {summary.get('Negative', 0)}
"""

    if st.button("📧 Send Result to Email"):
        send_email(summary_text)
        st.success("Email sent successfully!")
