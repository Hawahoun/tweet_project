"""
Partie 3 - Représentation des données.
Choix retenu : TF-IDF.
Justification : dataset de taille moyenne (~60k tweets courts), TF-IDF offre
un excellent compromis performance/coût de calcul, une bonne interprétabilité
(poids par mot) et fonctionne très bien avec des modèles linéaires (Logistic
Regression, Naive Bayes, SVM) sans nécessiter de GPU ni de temps
d'entraînement long, contrairement aux embeddings denses (Word2Vec, BERT)
qui apportent un gain marginal ici vu la brièveté et le caractère bruité
des tweets.
"""
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from scipy import sparse
import os

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)


def main():
    df = pd.read_csv("data/processed/clean_tweets.csv")
    df["clean_message"] = df["clean_message"].fillna("")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["clean_message"], df["label"],
        test_size=0.2, random_state=42, stratify=df["label"]
    )

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    joblib.dump(vectorizer, "models/tfidf_vectorizer.joblib")
    sparse.save_npz("data/processed/X_train.npz", X_train)
    sparse.save_npz("data/processed/X_test.npz", X_test)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)

    print(f"TF-IDF: {X_train.shape[1]} features")
    print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")


if __name__ == "__main__":
    main()
