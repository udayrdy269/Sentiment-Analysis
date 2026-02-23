import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import CountVectorizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

st.set_page_config(page_title="Customer Review Sentiment Analysis")

st.title("Customer Review Sentiment Analysis")
st.write("Upload a CSV file containing customer reviews")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    if "review_text" not in df.columns:
        st.error("CSV must contain 'review_text' column")
    else:
        reviews = df["review_text"].astype(str)

        # Step 1: Create simple labels (for training)
        def label_sentiment(text):
            text = text.lower()
            if any(w in text for w in ["good", "excellent", "great", "amazing", "love"]):
                return 2   # Positive
            elif any(w in text for w in ["bad", "poor", "worst", "late", "damaged"]):
                return 0   # Negative
            else:
                return 1   # Neutral

        labels = reviews.apply(label_sentiment)

        # Step 2: Convert text → numbers
        vectorizer = CountVectorizer()
        X = vectorizer.fit_transform(reviews).toarray()
        y = to_categorical(labels, 3)

        # Step 3: Build ANN model
        model = Sequential([
            Dense(32, activation="relu", input_shape=(X.shape[1],)),
            Dense(3, activation="softmax")
        ])

        model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        # Step 4: Train model
        model.fit(X, y, epochs=5, verbose=0)

        # Step 5: Predict sentiment
        predictions = np.argmax(model.predict(X), axis=1)

        sentiment_map = {
            2: "Positive 😀",
            1: "Neutral 😐",
            0: "Negative 😡"
        }

        df["Predicted_Sentiment"] = [sentiment_map[i] for i in predictions]

        st.subheader("Results")
        st.dataframe(df[["review_text", "Predicted_Sentiment"]])

        st.subheader("Summary")
        st.bar_chart(df["Predicted_Sentiment"].value_counts())
