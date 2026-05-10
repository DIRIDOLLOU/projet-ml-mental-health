# Mental Health in Tech — Prédiction ML

Projet de Machine Learning visant à prédire si une personne travaillant dans la tech a déjà consulté un professionnel de santé mentale, basé sur le dataset **OSMI Mental Health in Tech Survey 2016**.

## Objectif

À partir de réponses à un questionnaire (taille de l'entreprise, télétravail, avantages santé, etc.), le modèle prédit si la personne a cherché un suivi psychologique.

## Modèles comparés

| Modèle | Optimisation |
|--------|-------------|
| Decision Tree | GridSearchCV (max_depth, min_samples_leaf) |
| Random Forest | GridSearchCV (n_estimators, max_depth, min_samples_leaf) |
| Logistic Regression | GridSearchCV (C) |
| KNeighbors | GridSearchCV (n_neighbors, weights) |
| VotingClassifier | Ensemble (DT + RF + LR) |
| AdaBoost | GridSearchCV (n_estimators, learning_rate) |

Le modèle retenu est le **Random Forest** (meilleur F1-score), sauvegardé via `joblib`.

## Stack technique

| Couche | Technologie |
|--------|-------------|
| Data / ML | Python, pandas, scikit-learn, joblib |
| Visualisation | matplotlib |
| Backend | Flask |
| Frontend | HTML / CSS |

## Structure du projet

```
projet-ml-mental-health/
├── data/
│   ├── raw/                    # Dataset original OSMI 2016
│   └── processed/              # Dataset nettoyé et final
├── notebooks/
│   ├── nettoyage.py            # Nettoyage et préparation des données
│   ├── EDA.py                  # Analyse exploratoire
│   └── modelisation.py         # Entraînement et comparaison des modèles
├── models/
│   ├── rf_model.joblib         # Modèle Random Forest final
│   └── ada_model.joblib        # Modèle AdaBoost
├── src/
│   ├── app.py                  # API Flask pour la prédiction
│   ├── formulaire.html         # Interface utilisateur
│   ├── model_info.json         # Features et valeurs par défaut
│   └── label_mappings.json     # Mapping des labels
└── rapport/
    └── EDA_Explications.docx   # Rapport d'analyse exploratoire
```

## Installation

```bash
# Cloner le projet
git clone https://github.com/DIRIDOLLOU/projet-ml-mental-health.git
cd projet-ml-mental-health

# Créer et activer l'environnement virtuel
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # macOS/Linux

# Installer les dépendances
pip install flask scikit-learn pandas numpy matplotlib joblib
```

## Lancement de l'application

```bash
cd src
python app.py
```

Ouvrir `http://127.0.0.1:5000` dans le navigateur.

## Dataset

[OSMI Mental Health in Tech Survey 2016](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-2016) — données anonymisées sur la santé mentale en milieu professionnel tech.

## Auteur

**DIRIDOLLOU** — [github.com/DIRIDOLLOU](https://github.com/DIRIDOLLOU)
