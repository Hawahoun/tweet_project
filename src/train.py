"""
Partie 4 - Construction des modèles.
Gestion du déséquilibre : class_weight='balanced' (stratégie simple et efficace,
évite d'inventer des données synthétiques comme SMOTE sur du texte parcimonieux
haute dimension, où SMOTE est peu pertinent).
Modèles comparés : Logistic Regression, Multinomial Naive Bayes, Random Forest.

Ce script se limite à l'entraînement des modèles et à la validation croisée.
L'évaluation sur l'ensemble de test (métriques, matrices de confusion, courbes
ROC) est réalisée séparément par src/evaluate.py (Partie 6), afin de garder
une étape de pipeline DVC dédiée à l'entraînement et une autre à l'évaluation,
conformément au pipeline minimal demandé (prétraitement -> entraînement ->
évaluation).
"""
import json
import time
import joblib
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import os

os.makedirs("models", exist_ok=True)


def load_train_data():
    X_train = sparse.load_npz("data/processed/X_train.npz")
    y_train = pd.read_csv("data/processed/y_train.csv")["label"]
    return X_train, y_train


def main():
    X_train, y_train = load_train_data()

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "naive_bayes": MultinomialNB(),  # pas de class_weight -> on rééquilibre via sample_weight
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=30, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
    }

    training_summary = {}
    for name, model in models.items():
        t0 = time.time()
        if name == "naive_bayes":
            # NB ne supporte pas class_weight nativement -> sample_weight équivalent
            classes = y_train.unique()
            n = len(y_train)
            weights = {c: n / (len(classes) * (y_train == c).sum()) for c in classes}
            sample_weight = y_train.map(weights)
            model.fit(X_train, y_train, sample_weight=sample_weight)
        else:
            model.fit(X_train, y_train)
        train_time = time.time() - t0

        # Validation croisée (5 folds) sur le F1-score, réalisée pendant l'entraînement
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)

        training_summary[name] = {
            "train_time_sec": round(train_time, 2),
            "cv_f1_mean": float(cv_scores.mean()),
            "cv_f1_std": float(cv_scores.std()),
        }

        joblib.dump(model, f"models/{name}.joblib")
        print(f"[train] {name} entraîné en {train_time:.2f}s "
              f"(CV F1 = {cv_scores.mean():.4f} +/- {cv_scores.std():.4f})")

    with open("reports/training_summary.json", "w") as f:
        json.dump(training_summary, f, indent=2)

    print("\nEntraînement terminé pour les 3 modèles. "
          "Lancer src/evaluate.py pour l'évaluation sur l'ensemble de test.")


if __name__ == "__main__":
    main()
