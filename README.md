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
│   ├── preprocessing.md   # Prétraitement et PCA
│   └── training.md        # Entraînement et optimisation
├── src/
│   ├── __init__.py
│   ├── data_loader.py     # Chargement et exploration
│   ├── preprocessing.py   # Prétraitement et séparation
│   ├── dimensionality.py  # Réduction de dimension (PCA)
│   ├── training.py        # Entraînement et GridSearchCV
│   ├── evaluation.py      # Accuracy et rapport de classification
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

1. Exploration et chargement du dataset FER2013.
2. Prétraitement, normalisation et séparation des données.
3. Réduction de dimension avec PCA.
4. Entraînement d'une régression logistique multinomiale.
5. Validation croisée et optimisation avec GridSearchCV.
6. Évaluation complète et matrice de confusion (à venir).
7. Analyse et interprétation des résultats (à venir).

## État du projet

**Phase actuelle : phases 1 à 5 terminées.**

- [x] Création de l'arborescence et configuration de l'environnement
- [x] Intégration locale du dataset FER2013
- [x] Exploration et visualisation des données
- [x] Chargement des images et des étiquettes
- [x] Aplatissement des images (48 × 48 → 2 304 caractéristiques)
- [x] Normalisation des pixels entre 0 et 1
- [x] Séparation entraînement/validation avec stratification
- [x] Préparation du jeu de test
- [x] Réduction de dimension avec PCA (100 composantes)
- [x] Entraînement de la régression logistique multinomiale
- [x] Première évaluation : accuracy et classification report
- [x] Validation croisée à cinq folds
- [x] Optimisation du paramètre C avec GridSearchCV
- [x] Comparaison du modèle initial et du modèle optimisé
- [ ] Matrice de confusion et analyse détaillée des erreurs
- [ ] Évaluation finale sur le jeu de test
- [ ] Tests et finalisation

### Résultats

Le dataset FER2013 contient **35 887 images**, réparties entre 28 709 images d'entraînement et 7 178 images de test.

Après séparation du jeu d'entraînement :

| Ensemble | Nombre d'images |
|---|---:|
| Entraînement | 22 967 |
| Validation | 5 742 |
| Test | 7 178 |

Chaque image est transformée en un vecteur de 2 304 pixels, puis normalisée entre 0 et 1.

La PCA réduit ensuite les caractéristiques à **100 composantes principales**, en conservant environ **89,75 % de la variance** des données d'entraînement.

Les premiers résultats de classification sont :

| Indicateur | Modèle initial | Modèle optimisé |
|---|---:|---:|
| Valeur de C | 1 | 10 |
| Accuracy validation | 37,03 % | 36,99 % |
| Macro F1-score validation | ≈ 0,28 | ≈ 0,28 |

La validation croisée avec GridSearchCV a sélectionné **C=10**, avec un macro F1 moyen de **0,2868** sur cinq folds.

L'optimisation n'a pas apporté d'amélioration notable. Les performances restent limitées, notamment pour les émotions *disgust*, *fear* et *angry*.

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

Le programme permet actuellement d'explorer le dataset, de préparer les données, d'appliquer la PCA, d'entraîner une régression logistique et d'optimiser le paramètre `C` avec GridSearchCV.

Il affiche également l'accuracy, le rapport de classification et les résultats de la validation croisée.

## Documentation

- `docs/exploration.md` : exploration du dataset et répartition des émotions.
- `docs/preprocessing.md` : aplatissement, normalisation, séparation des données et PCA.
- `docs/training.md` : entraînement de la régression logistique, validation croisée et optimisation avec GridSearchCV.

## Contexte

Ce dépôt correspond à une implémentation personnelle et modulaire du projet universitaire, distincte du notebook Google Colab collaboratif du groupe.

L'objectif est de comprendre, développer et documenter chaque étape du pipeline de Machine Learning.