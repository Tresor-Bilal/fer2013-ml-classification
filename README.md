# FER2013 — Facial Emotion Classification

Projet de Machine Learning consacré à la classification des émotions faciales à partir du dataset **FER2013**, dans le cadre du Bachelor 3 Intelligence Artificielle à ECE Paris (2026–2027).

## Objectif

Développer un pipeline de classification supervisée permettant de reconnaître sept émotions faciales à partir d'images en niveaux de gris de 48 × 48 pixels.

Les émotions étudiées sont :

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

L'approche repose sur des méthodes classiques de Machine Learning, principalement **PCA (Principal Component Analysis)** et **régression logistique multinomiale**, avec la bibliothèque scikit-learn.

## Technologies

- Python 3.13
- NumPy et Pandas
- Scikit-learn
- Matplotlib et Seaborn
- Pillow
- Conda
- Jupyter

## Architecture

```text
fer2013-ml-classification/
├── data/                  # Dataset FER2013
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # Chargement des données
│   ├── preprocessing.py   # Prétraitement
│   ├── dimensionality.py  # Réduction de dimension (PCA)
│   ├── training.py        # Entraînement et optimisation
│   ├── evaluation.py      # Évaluation des performances
│   └── pipeline.py        # Orchestration du pipeline
├── tests/                 # Tests
├── outputs/               # Résultats et graphiques
├── main.py                # Point d'entrée
├── environment.yml        # Dépendances Conda
├── .gitignore
└── README.md
```

## Installation

Cloner le dépôt :

```bash
git clone https://github.com/Tresor-Bilal/fer2013-ml-classification.git
cd fer2013-ml-classification
```

Créer et activer l'environnement Conda :

```bash
conda env create -f environment.yml
conda activate fer2013-ml
```

Vérifier l'environnement :

```bash
python --version
```

## Méthodologie prévue

1. Chargement et exploration du dataset FER2013.
2. Prétraitement et normalisation des images.
3. Réduction de dimension avec PCA.
4. Entraînement d'une régression logistique multinomiale.
5. Optimisation des hyperparamètres avec GridSearchCV.
6. Évaluation : accuracy, classification report et matrice de confusion.
7. Analyse et interprétation des résultats.

## État du projet

**Phase actuelle : préparation de l'environnement.**

- [x] Création de l'arborescence
- [x] Configuration de l'environnement Conda
- [x] Vérification des bibliothèques
- [x] Configuration de Git
- [ ] Intégration du dataset FER2013
- [ ] Implémentation du pipeline ML
- [ ] Entraînement et optimisation
- [ ] Évaluation et analyse
- [ ] Tests et finalisation

Les modules Python sont actuellement des fichiers préparatoires. Les fonctionnalités de Machine Learning ne sont pas encore implémentées.

## Données

Le dataset FER2013 n'est pas inclus dans le dépôt Git.

Les données doivent être obtenues séparément depuis Kaggle et placées dans le répertoire `data/`, conformément aux conditions d'utilisation du dataset.

## Contexte

Ce dépôt correspond à une implémentation personnelle et modulaire du projet universitaire, distincte du notebook Google Colab collaboratif du groupe.

L'objectif est de comprendre, développer et documenter chaque étape du pipeline de Machine Learning.
