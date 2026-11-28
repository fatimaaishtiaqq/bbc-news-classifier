# BBC News Topic Classifier

Semester Project, Machine Learning Fundamentals (AIC354), COMSATS University Islamabad, Lahore Campus.  
Student: Fatima Ishtiaq (`SP24-BSE-026`) | Instructor: Dr. Rao Muhammad Adeel Nawab.

Predicts the topic of a news article (`business`, `entertainment`, `politics`, `sport`, or `tech`) from raw text.

- **Data:** BBC News dataset (2,225 articles, 5 roughly balanced classes)
- **Features:** TF-IDF (word uni-grams)
- **Model:** Logistic Regression (best of 6 algorithms compared)
- **Validation:** 10-fold stratified cross-validation
- **Accuracy:** 98.5%

## Files
- `app.py`: Streamlit web app
- `.streamlit/config.toml`: UI theme configuration (60/30/10 palette)
- `bbc_model.pkl`: trained TF-IDF + Logistic Regression pipeline
- `bbc.csv`: dataset (used as a retrain fallback if the pickle fails to load)
- `requirements.txt`: Python dependencies

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
