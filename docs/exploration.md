# Partie 1 — Exploration du dataset FER2013

## 1. Présentation du dataset

FER2013 (Facial Expression Recognition 2013) est un jeu de données utilisé pour la reconnaissance des émotions à partir d'images de visages.

Il contient **35 887 images**, réparties en sept catégories : `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad` et `surprise`.

Le dataset est organisé en deux ensembles :
- **Train :** 28 709 images.
- **Test :** 7 178 images.

## 2. Répartition des émotions

| Émotion | Train | Test |
|---|---:|---:|
| Angry | 3 995 | 958 |
| Disgust | 436 | 111 |
| Fear | 4 097 | 1 024 |
| Happy | 7 215 | 1 774 |
| Neutral | 4 965 | 1 233 |
| Sad | 4 830 | 1 247 |
| Surprise | 3 171 | 831 |
| **Total** | **28 709** | **7 178** |

## 3. Visualisation des images

Une image de chaque catégorie a été examinée avec Pillow et Matplotlib.

Les images examinées présentent les caractéristiques suivantes :

- Dimensions : **48 × 48 pixels**.
- Mode de couleur : **L (niveaux de gris)**.

Les sept catégories ont également été représentées dans une figure Matplotlib afin d'observer des exemples d'expressions faciales.

## 4. Analyse de la répartition des classes

Le diagramme en barres de l'ensemble d'entraînement met en évidence un déséquilibre entre les différentes émotions.

L'émotion `happy` est la plus représentée avec **7 215 images**, tandis que `disgust` est la moins représentée avec seulement **436 images**.

Ce déséquilibre pourrait influencer l'apprentissage du modèle, notamment pour les émotions disposant de moins d'exemples.

## 5. Conclusion

Cette première étape a permis d'explorer l'organisation du dataset FER2013, de compter les images, de visualiser des exemples et d'identifier un déséquilibre entre les classes.

Ces observations serviront de base aux prochaines étapes du projet, notamment le prétraitement des images, la réduction de dimension par PCA et la classification par régression logistique multinomiale.