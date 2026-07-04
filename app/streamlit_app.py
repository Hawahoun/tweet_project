"""
Partie 7 - Option A : Application Streamlit.
Lancer avec : streamlit run app/streamlit_app.py
"""
import streamlit as st
import joblib
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocess import clean_text

st.set_page_config(page_title="Détection de Tweets Suspects", page_icon="🕵️")

@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("models/tfidf_vectorizer.joblib")
    model_path = "models/logistic_regression_tuned.joblib"
    if not os.path.exists(model_path):
        model_path = "models/logistic_regression.joblib"
    model = joblib.load(model_path)
    return vectorizer, model

vectorizer, model = load_artifacts()

st.title("🕵️ Détection de Tweets Suspects")
st.markdown(
    "Cette application utilise un modèle de **Régression Logistique** entraîné "
    "sur des représentations **TF-IDF** pour prédire si un tweet est suspect."
)

tweet = st.text_area("Saisissez un tweet :", height=100,
                      placeholder="Ex: This is such a wonderful day!")

if st.button("Analyser le tweet", type="primary"):
    if not tweet.strip():
        st.warning("Merci de saisir un tweet.")
    else:
        cleaned = clean_text(tweet)
        X = vectorizer.transform([cleaned])
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]

        label_map = {0: "🚩 Suspect", 1: "✅ Non suspect"}
        st.subheader(f"Résultat : {label_map[pred]}")

        col1, col2 = st.columns(2)
        col1.metric("Probabilité 'Suspect' (0)", f"{proba[0]*100:.1f}%")
        col2.metric("Probabilité 'Non suspect' (1)", f"{proba[1]*100:.1f}%")

        st.progress(float(proba[1]))
        with st.expander("Texte après prétraitement"):
            st.code(cleaned or "(vide après nettoyage)")

st.markdown("---")
st.caption("Projet Examen Final - Détection de Tweets Suspects avec Git et DVC")
