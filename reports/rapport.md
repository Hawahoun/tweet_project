---
title: "Détection de Tweets Suspects avec Git et DVC"
subtitle: "Rapport de projet — Examen Final"
author: "Ihsaan"
date: "Juillet 2026"
geometry: margin=2.5cm
fontsize: 11pt
---

# Introduction

## Présentation du problème

Les réseaux sociaux, et Twitter en particulier, sont devenus un canal majeur
de diffusion d'information mais aussi de contenus suspects, haineux ou
trompeurs. Ce projet a pour objectif de construire un système complet de
classification automatique capable de distinguer les tweets **suspects**
(label 0) des tweets **non suspects** (label 1), à partir d'un jeu de données
de 60 000 tweets.

Au-delà de la performance du modèle, le projet met en pratique l'ensemble du
cycle de vie d'un projet de Machine Learning : exploration des données,
prétraitement du texte, représentation vectorielle, construction et
comparaison de modèles, gestion du déséquilibre des classes, optimisation
d'hyperparamètres, et déploiement, le tout avec une gestion rigoureuse des
données et du code via **Git** et **DVC (Data Version Control)**.

# Méthodologie

## Exploration des données

Le dataset brut contient 60 000 tweets répartis en deux colonnes (`message`,
`label`), sans valeur manquante. On note 293 doublons (message strictement
identique), retirés lors du prétraitement. La caractéristique la plus
marquante est le **fort déséquilibre des classes** : 89,8 % des tweets sont
étiquetés « non suspect » (label 1) contre seulement 10,2 % « suspect »
(label 0). La longueur des messages varie de 6 à 186 caractères, avec une
moyenne de 74 caractères, cohérente avec la nature courte des tweets.

![Distribution des classes](figures/class_distribution.png)

![Distribution de la longueur des tweets par classe](figures/message_length_distribution.png)

## Prétraitement du texte

Le nettoyage du texte comprend, dans l'ordre : mise en minuscules,
suppression des URLs, suppression des mentions (`@utilisateur`), suppression
du symbole `#` (le mot du hashtag est conservé), suppression des caractères
spéciaux et de la ponctuation, suppression des stop words anglais (le corpus
étant très majoritairement anglophone), puis lemmatisation avec WordNet.
Les tweets vides après nettoyage sont écartés, ainsi que les doublons,
ramenant le dataset à 59 416 lignes exploitables.

## Représentation des données

L'approche retenue est le **TF-IDF** (unigrammes + bigrammes, vocabulaire
limité à 20 000 termes les plus informatifs). Ce choix est justifié par la
nature du corpus : des tweets courts et bruités, pour lesquels TF-IDF offre
un excellent compromis entre performance, interprétabilité (poids explicite
par terme) et coût de calcul, sans nécessiter de GPU ni de temps
d'entraînement long comme des embeddings denses (Word2Vec, BERT), dont le
gain se révèle marginal sur ce type de texte très court.

## Gestion du déséquilibre des classes

La stratégie retenue est la pondération des classes (`class_weight =
"balanced"`) pour la régression logistique et le Random Forest, et une
pondération équivalente par échantillon (`sample_weight`) pour le Naive
Bayes multinomial, qui ne supporte pas nativement `class_weight`. Cette
approche a été préférée à un rééchantillonnage synthétique de type SMOTE,
peu adapté à des vecteurs TF-IDF de très haute dimension et parcimonieux.

## Modèles évalués

Trois algorithmes ont été entraînés et comparés :

- **Logistic Regression**
- **Multinomial Naive Bayes**
- **Random Forest** (200 arbres, profondeur max 30)

Chaque modèle a été entraîné sur 80 % des données (47 532 tweets) et évalué
sur les 20 % restants (11 884 tweets), avec une répartition stratifiée
préservant la proportion des classes. Une validation croisée à 5 plis (5-fold
cross-validation) sur le F1-score a également été réalisée pour vérifier la
stabilité des performances.

# Résultats

## Comparaison des modèles

| Modèle               | Accuracy | Precision | Recall | F1-score | ROC-AUC | Temps d'entraînement |
|-----------------------|:--------:|:---------:|:------:|:--------:|:-------:|:---------------------:|
| Logistic Regression   | 0.976    | 0.981     | 0.992  | **0.986**| 0.950   | 0.2 s                 |
| Naive Bayes           | 0.843    | 0.981     | 0.842  | 0.906    | 0.922   | 0.01 s                |
| Random Forest         | 0.969    | 0.969     | 0.997  | 0.983    | 0.923   | 5.4 s                 |

La **Logistic Regression** obtient les meilleures performances globales
(F1 = 0.986, ROC-AUC = 0.950), avec une variance très faible en validation
croisée (écart-type F1 = 0.0009), signe d'une bonne stabilité. Le Random
Forest arrive en deuxième position avec un excellent rappel (0.997) mais un
temps d'entraînement nettement plus élevé. Le Naive Bayes, plus simple,
souffre d'un rappel plus faible (0.842) sur la classe majoritaire malgré une
précision élevée.

## Matrice de confusion et courbe ROC (meilleur modèle)

![Matrice de confusion - Logistic Regression](figures/confusion_matrix_logistic_regression.png){ width=45% }
![Courbe ROC - Logistic Regression](figures/roc_curve_logistic_regression.png){ width=45% }

## Optimisation des hyperparamètres

Une recherche par grille (`GridSearchCV`, 5 folds, scoring F1) a été menée
sur la Logistic Regression, en faisant varier le paramètre de régularisation
`C` (0.01, 0.1, 1, 10) et le solveur (`liblinear`, `lbfgs`). Les paramètres
optimaux obtenus sont :

- **C = 10**
- **penalty = l2**
- **solver = liblinear**
- **F1 (validation croisée) = 0.985**

Ce résultat confirme qu'une régularisation faible (C élevé) est préférable
ici, le modèle bénéficiant de la richesse du vocabulaire TF-IDF sans
sur-apprentissage notable, probablement grâce au volume de données
disponible.

## Gestion des données et reproductibilité (DVC)

Le projet est versionné avec **Git** pour le code et **DVC** pour les
données et modèles. Le dataset brut est suivi via `data/raw/tweets_suspect.csv.dvc`
et poussé vers un stockage distant. Le pipeline complet est défini dans
`dvc.yaml` en 6 étapes (`eda`, `preprocess`, `features`, `train`, `evaluate`,
`tune`), chacune avec ses dépendances, paramètres (`params.yaml`) et sorties
explicites. L'entraînement (`train.py`) et l'évaluation (`evaluate.py`) sont
volontairement séparés en deux étapes distinctes : la première entraîne les
3 modèles et effectue la validation croisée, la seconde recharge les modèles
sauvegardés et calcule les métriques de test, matrices de confusion et
courbes ROC. La commande `dvc repro` a été exécutée avec succès de bout en
bout, garantissant qu'un tiers peut reproduire l'intégralité des résultats
via :

```bash
dvc pull
dvc repro
```

## Déploiement

Deux interfaces de prédiction ont été développées :

- Une **application Streamlit** (`app/streamlit_app.py`) permettant de
  saisir un tweet et d'obtenir instantanément la prédiction ainsi que les
  probabilités associées à chaque classe.
- Une **API FastAPI** (`app/api.py`) exposant un endpoint `POST /predict`
  acceptant un texte en entrée et renvoyant la classe prédite, le texte
  nettoyé et les probabilités. Les deux interfaces ont été testées avec succès
  sur des exemples positifs et négatifs.

![Interface Streamlit - saisie d'un tweet](figures/streamlit_screenshot_empty.png)

![Interface Streamlit - résultat de la prédiction avec probabilités](figures/streamlit_screenshot_result.png)

![Test réel de l'API FastAPI via curl (POST /predict)](figures/api_test_terminal.png)

## Captures d'écran du pipeline DVC

![Pipeline DVC (dvc dag) et statut de reproductibilité (dvc status)](figures/dvc_pipeline_terminal.png)

# Discussion

## Limites du projet

- Le dataset ne fournit pas de définition explicite de ce qui constitue un
  tweet « suspect » ; l'étiquetage binaire limite l'interprétation fine du
  phénomène (désinformation, discours haineux, spam, etc. ne sont pas
  distingués).
- Le fort déséquilibre des classes (90/10), bien que compensé par la
  pondération des classes, reste un facteur de risque pour la généralisation
  du modèle sur des tweets suspects rares ou atypiques.
- Le prétraitement est calibré pour l'anglais (stop words, lemmatisation
  WordNet) ; les tweets dans d'autres langues sont traités de façon
  sous-optimale.
- TF-IDF ne capture pas le contexte sémantique ni l'ordre des mots au-delà
  des bigrammes, contrairement à des approches contextuelles comme BERT.

## Difficultés rencontrées

La principale difficulté a résidé dans le choix d'une stratégie de gestion
du déséquilibre adaptée à des vecteurs TF-IDF de haute dimension, où les
techniques de sur-échantillonnage synthétique (SMOTE) sont moins pertinentes
que sur des données tabulaires denses. La pondération des classes s'est
avérée être un compromis efficace et peu coûteux.

## Perspectives d'amélioration

- Tester des représentations contextuelles (Sentence Transformers, BERT
  fine-tuné) pour capter davantage de nuances sémantiques.
- Explorer un ré-étiquetage ou un enrichissement du dataset avec des
  catégories plus fines (désinformation, haine, spam).
- Ajouter un monitoring de dérive du modèle (data drift) en production,
  couplé à MLflow pour le suivi des expériences en complément de DVC.
- Conteneuriser le déploiement (Docker) et automatiser les tests via une
  intégration continue (CI/CD).

# Conclusion

Ce projet a permis de mettre en œuvre un pipeline complet et reproductible
de détection de tweets suspects, depuis l'exploration des données jusqu'au
déploiement, avec une gestion rigoureuse via Git et DVC. Le modèle de
Logistic Regression sur représentation TF-IDF, optimisé par recherche
d'hyperparamètres, atteint un F1-score de 0.986 et un ROC-AUC de 0.950,
constituant une base solide pour une mise en production, moyennant les
améliorations discutées ci-dessus.
