"""
Partie 4 - Construction des modèles.
Gestion du déséquilibre : class_weight='balanced' (stratégie simple et efficace,
évite d'inventer des données synthétiques comme SMOTE sur du texte parcimonieux
haute dimension, où SMOTE est peu pertinent).
Modèles comparés : Logistic Regression, Multinomial Naive Bayes, Random Forest.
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
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

os.makedirs("models", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)


def load_data():
    X_train = sparse.load_npz("data/processed/X_train.npz")
    X_test = sparse.load_npz("data/processed/X_test.npz")
    y_train = pd.read_csv("data/processed/y_train.csv")["label"]
    y_test = pd.read_csv("data/processed/y_test.csv")["label"]
    return X_train, X_test, y_train, y_test


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Matrice de confusion - {name}")
    plt.colorbar()
    plt.xticks([0, 1], ["Suspect (0)", "Non suspect (1)"])
    plt.yticks([0, 1], ["Suspect (0)", "Non suspect (1)"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                      color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.ylabel("Vraie classe")
    plt.xlabel("Classe prédite")
    plt.tight_layout()
    plt.savefig(f"reports/figures/confusion_matrix_{name}.png", dpi=120)
    plt.close()

    # Courbe ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(4.5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title(f"Courbe ROC - {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"reports/figures/roc_curve_{name}.png", dpi=120)
    plt.close()

    return metrics


def main():
    X_train, X_test, y_train, y_test = load_data()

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

    results = {}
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

        metrics = evaluate_model(name, model, X_test, y_test)
        metrics["train_time_sec"] = round(train_time, 2)

        # Validation croisée (5 folds) sur le F1-score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)
        metrics["cv_f1_mean"] = float(cv_scores.mean())
        metrics["cv_f1_std"] = float(cv_scores.std())

        results[name] = metrics
        joblib.dump(model, f"models/{name}.joblib")
        print(f"{name}: {metrics}")

    with open("reports/model_comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    # Tableau comparatif
    df_results = pd.DataFrame(results).T
    df_results.to_csv("reports/model_comparison.csv")
    print("\n=== Comparaison des modèles ===")
    print(df_results.round(4))


if __name__ == "__main__":
    main()
