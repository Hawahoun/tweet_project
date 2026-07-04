"""
Partie 7 - Option B : API FastAPI.
Lancer avec : uvicorn app.api:app --reload --host 0.0.0.0 --port 8000
Puis tester : curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d '{"text": "This is a wonderful day!"}'
Documentation interactive auto-générée : http://localhost:8000/docs
"""
import os
import sys

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocess import clean_text

app = FastAPI(
    title="API de Détection de Tweets Suspects",
    description="Prédit si un tweet est suspect (0) ou non suspect (1) à partir d'un modèle TF-IDF + Logistic Regression.",
    version="1.0.0",
)

VECTORIZER_PATH = "models/tfidf_vectorizer.joblib"
MODEL_PATH = "models/logistic_regression_tuned.joblib"
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "models/logistic_regression.joblib"

vectorizer = joblib.load(VECTORIZER_PATH)
model = joblib.load(MODEL_PATH)


class TweetRequest(BaseModel):
    text: str


class PredictionResponse(BaseModel):
    text: str
    cleaned_text: str
    prediction: int
    label: str
    probability_suspect: float
    probability_not_suspect: float


@app.get("/")
def root():
    return {"message": "API de détection de tweets suspects. Voir /docs pour la documentation."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: TweetRequest):
    cleaned = clean_text(request.text)
    X = vectorizer.transform([cleaned])
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]

    return PredictionResponse(
        text=request.text,
        cleaned_text=cleaned,
        prediction=pred,
        label="Suspect" if pred == 0 else "Non suspect",
        probability_suspect=round(float(proba[0]), 4),
        probability_not_suspect=round(float(proba[1]), 4),
    )
