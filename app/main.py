from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
import re

def clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"http\S+|www\S+", "", t)
    t = re.sub(r"[^a-z\s]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

app = FastAPI()
model = joblib.load('fake_news_model.pkl')
tfidf_text = joblib.load('text_vectorizer.pkl')
tfidf_title = joblib.load('title_vectorizer.pkl')

class NewsInput(BaseModel):
    title: str
    text: str
    word_count: int | None = None

@app.post("/predict")
def predict_news(news: NewsInput):
    title = clean_text(news.title)
    text = clean_text(news.text)
    wc_vector = csr_matrix([[news.word_count or len(text.split())]])
    title_vec = tfidf_title.transform([title])
    text_vec = tfidf_text.transform([text])
    X = hstack([title_vec, text_vec, wc_vector])
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    confidence = max(probabilities)
    
    label = "Real" if prediction == 1 else "Fake"
    
    return {
        "prediction": label,
        "confidence": round(confidence, 3),
        "probabilities": {
            "fake": round(probabilities[0], 3),
            "real": round(probabilities[1], 3)
        },
        "explanation": "Model distinguishes professional journalism from opinion pieces and casual content"
    }
