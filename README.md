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
├── data/                  # Dataset FER2013 (non versionné)
├── docs/
│   ├── exploration.md     # Exploration du dataset
│   └── preprocessing.md   # Prétraitement et PCA
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # Chargement et exploration
│   ├── preprocessing.py   # Prétraitement et séparation
│   ├── dimensionality.py  # Réduction de dimension (PCA)
│   ├── training.py        # Entraînement et optimisation (à venir)
│   ├── evaluation.py      # Évaluation (à venir)
│   └── pipeline.py        # Orchestration (à venir)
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

## Méthodologie

1. Chargement et exploration du dataset FER2013.
2. Prétraitement et normalisation des images.
3. Séparation des données d'entraînement et de validation.
4. Réduction de dimension avec PCA.
5. Entraînement d'une régression logistique multinomiale.
6. Optimisation des hyperparamètres avec GridSearchCV.
7. Évaluation : accuracy, classification report et matrice de confusion.
8. Analyse et interprétation des résultats.

## État du projet

**Phase actuelle : prétraitement et PCA terminés.**

- [x] Création de l'arborescence
- [x] Configuration de l'environnement Conda
- [x] Vérification des bibliothèques
- [x] Configuration de Git
- [x] Intégration locale du dataset FER2013
- [x] Exploration et visualisation des données
- [x] Chargement des images et des étiquettes
- [x] Aplatissement des images (48 × 48 → 2 304 caractéristiques)
- [x] Normalisation des pixels entre 0 et 1
- [x] Séparation entraînement/validation avec stratification
- [x] Préparation du jeu de test
- [x] Réduction de dimension avec PCA (100 composantes)
- [ ] Entraînement de la régression logistique multinomiale
- [ ] Optimisation avec GridSearchCV
- [ ] Évaluation et analyse des performances
- [ ] Tests et finalisation

### Premiers résultats

Le dataset FER2013 contient **35 887 images**, réparties entre 28 709 images d'entraînement et 7 178 images de test.

Après séparation du jeu d'entraînement :

| Ensemble | Nombre d'images |
|---|---:|
| Entraînement | 22 967 |
| Validation | 5 742 |
| Test | 7 178 |

Chaque image est transformée en un vecteur de 2 304 pixels, puis normalisée entre 0 et 1.

La PCA réduit ensuite les 2 304 caractéristiques à **100 composantes principales**, en conservant environ **89,75 % de la variance** des données d'entraînement.

Ces résultats concernent la préparation des données et ne constituent pas encore des performances de classification.

## Données

Le dataset FER2013 n'est pas inclus dans le dépôt Git.

Les données doivent être obtenues séparément depuis Kaggle et placées dans l'arborescence suivante :

```text
data/
└── fer2013/
    ├── train/
    │   ├── angry/
    │   ├── disgust/
    │   ├── fear/
    │   ├── happy/
    │   ├── neutral/
    │   ├── sad/
    │   └── surprise/
    └── test/
        ├── angry/
        ├── disgust/
        ├── fear/
        ├── happy/
        ├── neutral/
        ├── sad/
        └── surprise/
```

## Exécution

Depuis la racine du projet :

```bash
python main.py
```

Le programme permet actuellement d'explorer le dataset, de préparer les données et d'appliquer la PCA.

L'entraînement et l'évaluation du modèle seront ajoutés progressivement.

## Documentation

- `docs/exploration.md` : exploration du dataset, répartition des émotions et caractéristiques des images.
- `docs/preprocessing.md` : aplatissement, normalisation, séparation des données et réduction de dimension avec PCA.

## Contexte

Ce dépôt correspond à une implémentation personnelle et modulaire du projet universitaire, distincte du notebook Google Colab collaboratif du groupe.

L'objectif est de comprendre, développer et documenter chaque étape du pipeline de Machine Learning.