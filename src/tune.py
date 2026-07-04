"""
Partie 6 - Optimisation.
GridSearchCV sur le meilleur modèle (Logistic Regression) identifié en Partie 4.
"""
import json
import joblib
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV


def main():
    X_train = sparse.load_npz("data/processed/X_train.npz")
    y_train = pd.read_csv("data/processed/y_train.csv")["label"]

    param_grid = {
        "C": [0.01, 0.1, 1, 10],
        "penalty": ["l2"],
        "solver": ["liblinear", "lbfgs"],
    }

    base_model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

    grid = GridSearchCV(
        base_model, param_grid, scoring="f1", cv=5, n_jobs=-1, verbose=1
    )
    grid.fit(X_train, y_train)

    result = {
        "best_params": grid.best_params_,
        "best_cv_f1": grid.best_score_,
    }

    with open("reports/best_hyperparameters.json", "w") as f:
        json.dump(result, f, indent=2)

    joblib.dump(grid.best_estimator_, "models/logistic_regression_tuned.joblib")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
