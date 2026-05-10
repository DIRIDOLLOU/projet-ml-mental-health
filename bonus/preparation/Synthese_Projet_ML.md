# Synthèse du Projet : Détection Précoce de la Dépression par Machine Learning

Ce document est une synthèse complète et dédoublonnée de l'ensemble des documents de cadrage du projet (sujet officiel, feuilles de route, propositions de timelines et répartitions).

## 1. Vue d'Ensemble
*   **Objectif** : Construire une application web capable de prédire précocement un état dépressif à partir de données comportementales (données cognitives, émotionnelles, sommeil, activité, etc.).
*   **Équipe** : Téo & Valentin (Ingé2 - IA).
*   **Durée ciblée** : 9 semaines (du 25 mars 2026 au 24 mai 2026).
*   **Deadline (Livrable)** : 24 mai 2026.
*   **Livrables Finaux** : Code source complet (Git), application finale fonctionnelle, modèles entraînés, rapport/support de présentation, et démonstration.

---

## 2. Répartition des Rôles

Le projet est divisé en deux grandes phases parallèles, permettant une efficacité maximale et une séparation claire des responsabilités.

### 🧑‍💻 Téo : Phase 1 - Data & Modélisation
Téo est responsable de la chaîne de traitement de la donnée et de la création de l'intelligence artificielle.
*   **Collecte & Cadrage** : Recherche de bases de données open data, vérification des licences, scraping si nécessaire, téléchargement et centralisation.
*   **Nettoyage & Préparation** : Traitement des valeurs manquantes, gestion des doublons et valeurs aberrantes, normalisation, encodage des variables catégorielles.
*   **Analyse Exploratoire (EDA)** : Statistiques descriptives, visualisation des distributions, matrices de corrélations.
*   **Feature Engineering** : Sélection manuelle et algorithmique des features pertinentes, réduction de dimensionnalité.
*   **Modélisation ML** : Création des jeux d'entraînement/validation/test, implémentation de plusieurs algorithmes (ex: Régression Logistique, Random Forest, SVM, Gradient Boosting).
*   **Évaluation & Tuning** : Calcul des métriques (Accuracy, Recall, Precision, F1-Score, AUC), ajustement des hyperparamètres, et sélection finale du meilleur modèle. Export du modèle final (ex: Pickle, Joblib).

### 🚀 Valentin : Phase 2 - Engineering, Application Web & Intégration
Valentin est responsable de l'infrastructure logicielle, du backend et de l'interface utilisateur.
*   **Architecture & Setup** : Choix de la stack, initialisation du dépôt Git, structure de l'application.
*   **API Backend** : Développement d'une API REST pour recevoir les requêtes contenant les données comportementales de l'utilisateur et renvoyer la prédiction.
*   **Design & UI (Frontend)** : Maquettage des écrans (saisie, résultats, explications), développement de l'interface utilisateur (responsive), gestion des états de chargement.
*   **Intégration du Modèle** : Connexion entre le frontend, l'API et le modèle exporté par Téo. Chargement du modèle pour effectuer de vraies prédictions.
*   **Tests & Optimisation** : Tests unitaires, de bout en bout (E2E), gestion des erreurs de saisie, validation des données, et optimisation des temps de réponse.
*   **Déploiement & Documentation** : Hébergement éventuel (cloud ou local pour la démo), rédaction de la documentation utilisateur/technique de l'application.

---

## 3. Timeline Détaillée (Semaine par Semaine)

Voici le rétroplanning parfait fusionnant toutes les contraintes et propositions :

*   **Semaine 1 (25 – 31 mars) : Fondations & Cadrage**
    *   **Téo** : Choix des sources de données, vérification de faisabilité, début de la collecte.
    *   **Valentin** : Setup technique (repo Git, choix stack), maquettage rapide de l'UI.
*   **Semaine 2 (1 – 7 avril) : Collecte & Architecture**
    *   **Téo** : Collecte effective (scripts API, téléchargements), centralisation et début du nettoyage massif.
    *   **Valentin** : Mise en place du squelette API/Web, développement du premier formulaire simulé.
*   **Semaine 3 (8 – 14 avril) : Nettoyage & Design**
    *   **Téo** : Nettoyage approfondi accompli, jeu de données exploitable créé, début exploration.
    *   **Valentin** : Design de l'UI terminé, base de persistance si besoin, gestion basique des erreurs HTTP/Formulaires.
*   **Semaine 4 (15 – 21 avril) : Analyse & Frontend**
    *   **Téo** : Analyse exploratoire (EDA) terminée, feature engineering, sélection finale des variables clés.
    *   **Valentin** : Développement Frontend finalisé, API interne capable d'accepter des données prétraitées.
*   **Semaine 5 (22 – 28 avril) : Intelligence Artificielle & Intégration initiale**
    *   **Téo** : Implémentation et premiers entraînements de la batterie de modèles ML sur les features retenues.
    *   **Valentin** : Intégration d'un premier mock de modèle ou d'une version très basique pour tester toute la chaîne de bout en bout. 
*   **Semaine 6 (29 avril – 5 mai) : Évaluation & Tests fonctionnels**
    *   **Téo** : Évaluation rigoureuse (métriques), comparaisons, tuning des hyperparamètres, sélection du modèle gagnant.
    *   **Valentin** : Tests fonctionnels (formulaire -> API -> modèle -> résultat), ajustement de l'ergonomie.
*   **Semaine 7 (6 – 12 mai) : Intégration du Modèle Final & Optimisations**
    *   **Téo** : Export définitif du modèle final (.pkl), documentation des inputs exacts attendus par le modèle.
    *   **Valentin** : Intégration et branchement du VRAI modèle, vérification de la cohérence, optimisations légères (vitesse).
*   **Semaine 8 (13 – 19 mai) : Recette & Démonstration**
    *   **Ensemble** : Tests finaux sur des cas d'usage réalistes.
    *   **Ensemble** : Préparation de l'environnement de démo (déploiement local ou cloud sécurisé), rédaction du scénario de présentation.
*   **Semaine 9 (20 – 24 mai) : Finalisation**
    *   **Ensemble** : Rédaction du rapport ou support slides.
    *   **Ensemble** : Répétition finale. Livraison au 24 mai.

---

## 4. Stack Technologique Recommandée
*   **Data & ML (Téo)** : Python (Pandas, Numpy, Scikit-learn, XGBoost, Matplotlib/Seaborn).
*   **Backend / API (Valentin)** : Python (FastAPI ou Flask).
*   **Frontend (Valentin)** : Option lourde (React.js, Vue.js) ou option Python rapide (Streamlit).
*   **Gestion de code et Outils** : Git, GitHub/GitLab, Jupyter Notebooks.

---

## 5. Bonnes Pratiques pour la Réussite
*   **Communication de bout en bout** : Le modèle conçu par Téo doit exactement correspondre aux formats de données que Valentin gère côté front/back. Définissez un contrat d'API très tôt.
*   **Versioning constant** : Utilisez Git dès le premier jour (attention à ne pas commiter de jeux de données massifs ou de mots de passe, utiliser `.gitignore` et `.env`).
*   **Reproductibilité** : Gardez des notebooks propres et documentés pour l'EDA et la modélisation. Téo devra figer les "requirements" (`requirements.txt`) pour que Valentin puisse faire tourner le modèle.
