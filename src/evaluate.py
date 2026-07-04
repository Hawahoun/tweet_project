"""
Partie 5/6 - Évaluation des modèles sur l'ensemble de test.

Charge les modèles entraînés par src/train.py, calcule les métriques
(Accuracy, Precision, Recall, F1-score, ROC-AUC), produit les matrices de
confusion et les courbes ROC, puis compare les 3 modèles.
"""
import json
import joblib
import pandas as pd
from scipy import sparse
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

MODEL_NAMES = ["logistic_regression", "naive_bayes", "random_forest"]

os.makedirs("reports/figures", exist_ok=True)


def load_test_data():
    X_test = sparse.load_npz("data/processed/X_test.npz")
    y_test = pd.read_csv("data/processed/y_test.csv")["label"]
    return X_test, y_test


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
    X_test, y_test = load_test_data()

    with open("reports/training_summary.json") as f:
        training_summary = json.load(f)

    results = {}
    for name in MODEL_NAMES:
        model = joblib.load(f"models/{name}.joblib")
        metrics = evaluate_model(name, model, X_test, y_test)
        # On rattache les infos d'entraînement (temps, CV) à l'évaluation finale
        metrics.update(training_summary.get(name, {}))
        results[name] = metrics
        print(f"[evaluate] {name}: {metrics}")

    with open("reports/model_comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    df_results = pd.DataFrame(results).T
    df_results.to_csv("reports/model_comparison.csv")

    print("\n=== Comparaison des modèles (ensemble de test) ===")
    print(df_results.round(4))

    best_model = df_results["f1_score"].astype(float).idxmax()
    print(f"\nMeilleur modèle (F1-score) : {best_model}")


if __name__ == "__main__":
    main()
