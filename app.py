import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "bbc_model.pkl"
CSV_PATH = APP_DIR / "bbc.csv"

EXAMPLES = {
    "Select an example...": "",
    "Business": "Central bank officials raised interest rates today after quarterly inflation figures pushed corporate borrowing higher.",
    "Sport": "United came back from two goals down in stoppage time to book their place in the FA Cup final.",
    "Tech": "New flagship phones arriving this autumn pack faster mobile chips, larger batteries, and upgraded camera sensors.",
    "Politics": "Lawmakers debated the proposed election bill in parliament ahead of Friday's vote.",
    "Entertainment": "Crowds packed cinemas over the weekend as the new comedy topped the domestic box office.",
}


def train_from_csv():
    df = pd.read_csv(CSV_PATH).dropna()
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 1), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=10)),
    ])
    pipe.fit(df["text"].astype(str), df["category"])
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipe, f)
    return pipe


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        try:
            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            # Retrain from CSV if the pickle fails to load (e.g. sklearn version mismatch).
            pass
    return train_from_csv()


st.set_page_config(page_title="BBC News Topic Classifier", layout="centered")
st.title("BBC News Topic Classifier")
st.write("Predicts news category (business, entertainment, politics, sport, tech) using TF-IDF + Logistic Regression.")

model = load_model()
classes = list(model.classes_)

choice = st.selectbox("Sample news text", list(EXAMPLES.keys()))
text = st.text_area("News text", value=EXAMPLES[choice], height=160, placeholder="Paste a headline or article...")

if st.button("Classify"):
    clean_text = text.strip()
    if not clean_text:
        st.warning("Please enter some news text.")
    else:
        probs = model.predict_proba([clean_text])[0]
        scores = pd.DataFrame({"Category": classes, "Confidence": probs}).sort_values("Confidence", ascending=False)
        top = scores.iloc[0]
        st.success(f"Predicted topic: {top['Category'].capitalize()} ({top['Confidence']:.1%})")
        st.bar_chart(scores.set_index("Category")["Confidence"])
        st.dataframe(scores.assign(Confidence=scores["Confidence"].map("{:.2%}".format)), hide_index=True)

st.caption("Fatima Ishtiaq (SP24-BSE-026) | AIC354 | COMSATS Lahore")
