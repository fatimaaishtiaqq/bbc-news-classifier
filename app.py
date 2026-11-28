import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "bbc_model.pkl"
CSV_PATH = APP_DIR / "bbc.csv"

SAMPLES = {
    "Ex 1": "Central bank officials raised interest rates today after quarterly inflation figures pushed corporate borrowing higher.",
    "Ex 2": "United came back from two goals down in stoppage time to book their place in the FA Cup final.",
    "Ex 3": "New flagship phones arriving this autumn pack faster mobile chips, larger batteries, and upgraded camera sensors.",
    "Ex 4": "Lawmakers debated the proposed election bill in parliament ahead of Friday's vote.",
    "Ex 5": "Crowds packed cinemas over the weekend as the new comedy topped the domestic box office.",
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


def explain_prediction(model, text, class_idx, top_n=6):
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    vec = tfidf.transform([text])
    indices = vec.nonzero()[1]
    if len(indices) == 0:
        return pd.DataFrame(columns=["Keyword", "TF-IDF", "Signal"])
    names = tfidf.get_feature_names_out()
    weights = vec.data * clf.coef_[class_idx, indices]
    df = pd.DataFrame({
        "Keyword": names[indices],
        "TF-IDF": vec.data,
        "Signal": weights,
    })
    return df.sort_values("Signal", ascending=False).head(top_n).reset_index(drop=True)


def on_sample_pick():
    choice = st.session_state.sample_pill
    if choice:
        st.session_state.news_input = SAMPLES[choice]


def clear_input():
    st.session_state.news_input = ""
    st.session_state.sample_pill = None


st.set_page_config(page_title="BBC News Topic Classifier", layout="wide")

# Tighten Streamlit's oversized default header/top padding on an 8px grid.
st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"], .block-container {
        max-width: 1120px;
        padding-top: 0.75rem !important;
        padding-bottom: 1rem !important;
    }
    [data-testid="stHeader"] {
        height: 2.25rem;
        background: transparent;
    }
    h1 {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "news_input" not in st.session_state:
    st.session_state.news_input = ""

model = load_model()
classes = list(model.classes_)

with st.sidebar:
    st.subheader("System Overview")
    st.markdown(
        "**Model:** TF-IDF + Logistic Regression  \n"
        "**Validation:** 10-fold stratified CV  \n"
        "**CV Accuracy:** 98.5%  \n"
        "**Dataset:** BBC News (2,225 articles)"
    )
    st.divider()
    st.subheader("Supported Topics")
    st.write("Business · Entertainment · Politics · Sport · Tech")
    st.divider()
    st.caption("Fatima Ishtiaq (SP24-BSE-026)  \nAIC354 · COMSATS Lahore")

st.title("BBC News Topic Classifier")
st.caption("Classify any news headline or article into business, entertainment, politics, sport, or tech.")

col_input, col_output = st.columns(2, gap="medium")

with col_input:
    with st.container(border=True, height=445):
        st.subheader("Article Input")
        st.text_area(
            "News headline or article",
            key="news_input",
            height=155,
            placeholder="Paste any news text here...",
            label_visibility="collapsed",
        )
        word_count = len(st.session_state.news_input.split())
        st.caption(f"Word count: {word_count}")

        btn_classify, btn_clear = st.columns([2, 1], gap="small")
        with btn_classify:
            classify_clicked = st.button("Classify", type="primary", width="stretch")
        with btn_clear:
            st.button("Clear", width="stretch", on_click=clear_input)

        st.pills(
            "Unlabelled test samples",
            list(SAMPLES.keys()),
            key="sample_pill",
            on_change=on_sample_pick,
        )

with col_output:
    with st.container(border=True, height=445):
        st.subheader("Prediction Result")
        clean_text = st.session_state.news_input.strip()

        if not clean_text:
            m1, m2 = st.columns(2, gap="small")
            m1.metric("Predicted Topic", "—", border=True)
            m2.metric("Confidence", "—", border=True)
            st.info("Paste an article or choose a test sample on the left to run inference.")
        elif classify_clicked or clean_text:
            probs = model.predict_proba([clean_text])[0]
            order = np.argsort(probs)[::-1]
            top_idx = int(order[0])
            second_idx = int(order[1])
            top_label = classes[top_idx].capitalize()
            top_prob = float(probs[top_idx])

            keywords_df = explain_prediction(model, clean_text, top_idx)
            if keywords_df.empty:
                m1, m2 = st.columns(2, gap="small")
                m1.metric("Predicted Topic", "Unknown", border=True)
                m2.metric("Confidence", "—", border=True)
                st.warning("No words matched the model vocabulary. Enter a longer English news sentence.")
            else:
                m1, m2 = st.columns(2, gap="small")
                m1.metric("Predicted Topic", top_label, border=True)
                m2.metric("Confidence", f"{top_prob:.1%}", border=True)

                if top_prob < 0.60:
                    st.info(
                        f"Close match with {classes[second_idx].capitalize()} ({probs[second_idx]:.1%})."
                    )

                scores = pd.DataFrame({
                    "Topic": [classes[i].capitalize() for i in order],
                    "Confidence": [float(probs[i]) for i in order],
                })
                st.dataframe(
                    scores,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Topic": st.column_config.TextColumn("Topic"),
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence",
                            min_value=0.0,
                            max_value=1.0,
                            format="percent",
                        ),
                    },
                )

                with st.expander("See extracted TF-IDF keywords"):
                    st.dataframe(
                        keywords_df.assign(
                            **{
                                "TF-IDF": keywords_df["TF-IDF"].map("{:.3f}".format),
                                "Signal": keywords_df["Signal"].map("{:+.3f}".format),
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )
