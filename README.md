# Détection de Tweets Suspects — Git & DVC

Projet de classification automatique de tweets suspects, couvrant l'ensemble du
cycle de vie ML : exploration, prétraitement, représentation, modélisation,
optimisation, évaluation et déploiement, avec gestion des données via **DVC**.

## Structure du projet

```
.
├── data/
│   ├── raw/tweets_suspect.csv          # dataset brut (versionné avec DVC)
│   └── processed/                      # données nettoyées + features (générées)
├── src/
│   ├── eda.py                          # Partie 1 - analyse exploratoire
│   ├── preprocess.py                   # Partie 1 - nettoyage du texte
│   ├── features.py                     # Partie 3 - TF-IDF + split train/test
│   ├── train.py                        # Partie 4 - entraînement des 3 modèles
│   ├── evaluate.py                     # Partie 5/6 - évaluation (métriques, matrices, ROC)
│   └── tune.py                         # Partie 6 - GridSearchCV
├── app/
│   ├── streamlit_app.py                # Partie 7 - Option A
│   └── api.py                          # Partie 7 - Option B (FastAPI)
├── models/                             # modèles entraînés (.joblib)
├── reports/
│   ├── figures/                        # visualisations (EDA, matrices, ROC)
│   ├── eda_summary.json
│   ├── model_comparison.json / .csv
│   └── best_hyperparameters.json
├── dvc.yaml / params.yaml / dvc.lock    # pipeline DVC
└── requirements.txt
```

## Dataset

60 000 tweets, 2 colonnes (`message`, `label`). Label `0` = suspect,
`1` = non suspect. Classes fortement déséquilibrées (~90% / 10%).

## Reproduire le projet

```bash
# 1. Cloner le dépôt et installer les dépendances
git clone <repo_url> && cd tweet_project
pip install -r requirements.txt

# 2. Récupérer les données versionnées avec DVC
dvc pull

# 3. Reproduire tout le pipeline (prétraitement -> features -> entraînement -> tuning)
dvc repro
```

Le pipeline est défini dans `dvc.yaml` avec 6 étapes : `eda`, `preprocess`,
`features`, `train`, `evaluate`, `tune`. DVC ne réexécute que les étapes dont
les dépendances ont changé. `train` entraîne les 3 modèles ; `evaluate` les
recharge et calcule les métriques/matrices de confusion/courbes ROC sur
l'ensemble de test, séparément de l'entraînement.

## Choix méthodologiques

- **Représentation** : TF-IDF (unigrammes + bigrammes, 20 000 features).
  Choisi pour son excellent rapport performance/coût sur des tweets courts,
  sans nécessiter de GPU ni d'entraînement long comme les embeddings denses
  (Word2Vec, BERT).
- **Déséquilibre des classes** : `class_weight="balanced"` (Logistic
  Regression, Random Forest) et pondération équivalente par `sample_weight`
  pour Naive Bayes.
- **Modèles comparés** : Logistic Regression, Multinomial Naive Bayes,
  Random Forest.
- **Meilleur modèle** : Logistic Regression (F1 = 0.986, ROC-AUC = 0.95),
  optimisé par GridSearchCV (`C=10`, `solver=liblinear`).

## Lancer les applications de déploiement

```bash
# Streamlit
streamlit run app/streamlit_app.py

# API FastAPI
uvicorn app.api:app --reload --host 0.0.0.0 --port 8000
# Documentation interactive : http://localhost:8000/docs
```

## Résultats (voir reports/model_comparison.csv pour le détail)

| Modèle              | Accuracy | Precision | Recall | F1     | ROC-AUC |
|----------------------|----------|-----------|--------|--------|---------|
| Logistic Regression  | 0.976    | 0.981     | 0.992  | 0.986  | 0.950   |
| Naive Bayes          | 0.843    | 0.981     | 0.842  | 0.906  | 0.922   |
| Random Forest        | 0.969    | 0.969     | 0.997  | 0.983  | 0.923   |

## Auteur

Projet réalisé dans le cadre de l'examen final "Détection de Tweets Suspects
avec Git et DVC".
