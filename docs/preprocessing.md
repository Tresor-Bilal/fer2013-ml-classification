# Prétraitement des données et réduction de dimension — FER2013

## 1. Objectif

Cette étape consiste à préparer les images du dataset FER2013 pour l'entraînement d'un modèle de classification des émotions faciales.

Les opérations réalisées sont :

- L'aplatissement des images.
- La normalisation des valeurs des pixels.
- La séparation des données d'entraînement et de validation.
- La préparation du jeu de test.
- La réduction de dimension avec PCA (Principal Component Analysis).

Ces traitements sont implémentés dans `src/preprocessing.py` et `src/dimensionality.py`.

## 2. Aplatissement des images

Les images du dataset FER2013 sont en niveaux de gris et possèdent une dimension de 48 × 48 pixels.

Chaque image est initialement représentée par une matrice de 48 lignes et 48 colonnes.

Pour utiliser ces images avec les algorithmes classiques de Machine Learning, nous transformons chaque matrice en un vecteur de 2 304 valeurs.

Cette transformation est réalisée avec la méthode `reshape()` de NumPy.

**Dimensions obtenues :**

- Avant aplatissement : `(28709, 48, 48)`
- Après aplatissement : `(28709, 2304)`

L'aplatissement ne modifie pas les valeurs des pixels. Il change uniquement la représentation des images.

## 3. Normalisation des pixels

Les valeurs des pixels d'une image en niveaux de gris sont comprises entre 0 et 255 :

- 0 représente le noir.
- 255 représente le blanc.
- Les valeurs intermédiaires représentent différentes intensités de gris.

Pour ramener les valeurs entre 0 et 1, nous divisons chaque pixel par 255.

La normalisation est effectuée avec NumPy, en utilisant le type `float32`.

**Résultats obtenus :**

- Valeur minimale : `0.0`
- Valeur maximale : `1.0`
- Type des données : `float32`
- Dimensions : `(28709, 2304)`

Cette opération permet de travailler avec des caractéristiques sur une échelle commune, ce qui facilite les traitements numériques suivants.

## 4. Séparation des données

Le dataset FER2013 possède déjà deux ensembles distincts :

- Un ensemble d'entraînement contenant 28 709 images.
- Un ensemble de test contenant 7 178 images.

Nous avons décidé de conserver le jeu de test séparé et de diviser uniquement les données d'entraînement pour obtenir un ensemble d'entraînement et un ensemble de validation.

La séparation est réalisée avec `train_test_split()` de scikit-learn, en utilisant :

- `test_size=0.2` : 20 % des données pour la validation.
- `random_state=42` : rendre la séparation reproductible.
- `stratify=y` : conserver approximativement la répartition des sept émotions dans les deux ensembles.

**Dimensions obtenues :**

| Ensemble | Nombre d'images | Nombre de caractéristiques |
|---|---:|---:|
| Entraînement | 22 967 | 2 304 |
| Validation | 5 742 | 2 304 |
| Test | 7 178 | 2 304 |

L'ensemble d'entraînement servira à apprendre les paramètres du modèle.

L'ensemble de validation permettra d'évaluer les premières performances et de guider les choix de paramètres.

L'ensemble de test sera réservé à l'évaluation finale.

## 5. Préparation des données de test

Les 7 178 images du jeu de test subissent les mêmes opérations d'aplatissement et de normalisation que les images d'entraînement.

Les étiquettes correspondantes sont conservées pour l'évaluation finale.

Le jeu de test n'est pas utilisé pour ajuster les transformations ou entraîner le modèle.

## 6. Réduction de dimension avec PCA

### 6.1. Principe

Après aplatissement, chaque image possède 2 304 caractéristiques.

La PCA (Principal Component Analysis) est une méthode de réduction de dimension permettant de représenter les données avec un nombre plus faible de caractéristiques.

Elle construit de nouvelles composantes principales à partir des caractéristiques initiales, en cherchant à conserver le maximum de variance possible.

Cette réduction permet notamment de diminuer la quantité de données à traiter lors de l'entraînement du modèle.

### 6.2. Configuration

Pour notre première expérimentation, nous avons choisi :

- `n_components=100`
- `random_state=42`

La PCA est ajustée uniquement sur les données d'entraînement avec `fit_transform()`.

La transformation apprise est ensuite appliquée aux ensembles de validation et de test avec `transform()`.

Cette méthode évite d'utiliser les informations des ensembles de validation et de test pour calculer les composantes principales.

### 6.3. Résultats obtenus

| Ensemble | Avant PCA | Après PCA |
|---|---|---|
| Entraînement | `(22967, 2304)` | `(22967, 100)` |
| Validation | `(5742, 2304)` | `(5742, 100)` |
| Test | `(7178, 2304)` | `(7178, 100)` |

**Variance expliquée totale : 89,75 %.**

Cela signifie que les 100 composantes principales conservent environ 89,75 % de la variance des données d'entraînement.

La dimension des images est ainsi réduite de 2 304 à 100 caractéristiques, soit une réduction d'environ 95,66 % du nombre de caractéristiques.

Il est important de préciser que la variance expliquée ne représente pas la précision du modèle de classification.

Les performances de classification seront mesurées après l'entraînement de la régression logistique multinomiale.

## 7. Bilan

Les étapes de préparation des données et de réduction de dimension sont terminées.

Les trois ensembles de données sont maintenant représentés par 100 composantes principales et peuvent être utilisés pour les prochaines étapes du projet.

La prochaine étape consistera à entraîner une régression logistique multinomiale, puis à optimiser ses hyperparamètres avec GridSearchCV.

Les performances seront ensuite évaluées à l'aide de l'accuracy, du classification report et de la matrice de confusion.