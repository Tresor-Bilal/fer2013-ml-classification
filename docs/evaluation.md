# Partie 6 — Évaluation du modèle et analyse des erreurs

## 1. Objectif

Cette étape consiste à évaluer les performances du modèle de régression logistique optimisé et à analyser ses erreurs de classification sur les données de validation.

L'évaluation repose sur l'accuracy, la précision, le rappel, le F1-score et la matrice de confusion.

## 2. Performances du modèle

Le modèle initial obtient une accuracy de **36,97 %** sur les données de validation, contre **37,01 %** pour le modèle optimisé avec GridSearchCV.

Le macro F1-score reste proche de **0,28** pour les deux modèles.

L'optimisation n'apporte donc pas d'amélioration notable. Le modèle reconnaît correctement un peu plus d'un tiers des images de validation.

## 3. Matrice de confusion

Une matrice de confusion a été générée pour comparer les émotions réelles aux émotions prédites par le modèle optimisé.

Elle est enregistrée dans `outputs/figures/confusion_matrix.png`.

Les lignes représentent les émotions réelles et les colonnes les émotions prédites. Les valeurs situées sur la diagonale correspondent aux bonnes prédictions.

## 4. Analyse des erreurs

L'analyse de la matrice met en évidence plusieurs observations :

- **Happy** est l'émotion la mieux reconnue en nombre, avec 1 017 images correctement classées sur 1 443.
- **Disgust** est très peu reconnue, avec seulement 1 image correctement classée sur 87.
- **Fear** est souvent confondue avec `happy` : 270 images sur 820.
- **Sad** est également souvent confondue avec `happy` : 324 images sur 966.
- Le modèle a tendance à prédire fréquemment l'émotion `happy`, même lorsque l'émotion réelle est différente.

Ces résultats montrent que les performances varient fortement selon les émotions.

## 5. Limites du modèle

Plusieurs éléments peuvent contribuer aux difficultés rencontrées :

- Le déséquilibre entre les classes, notamment le faible nombre d'images de l'émotion `disgust`.
- La faible résolution des images (48 × 48 pixels).
- La difficulté à distinguer certaines expressions faciales.
- Les limites de la régression logistique pour reconnaître des caractéristiques visuelles complexes.

Ces facteurs constituent des explications possibles, mais leur influence exacte n'a pas été mesurée séparément.

## 6. Conclusion

L'évaluation montre que la régression logistique permet de reconnaître certaines émotions, mais que ses performances restent limitées sur FER2013.

L'optimisation des hyperparamètres n'a pas apporté d'amélioration significative.

La matrice de confusion permet de mieux comprendre les erreurs du modèle et met en évidence les difficultés rencontrées pour plusieurs émotions, notamment `disgust`, `fear` et `sad`.

Ces résultats correspondent à l'évaluation sur les données de validation. Le jeu de test indépendant sera utilisé lors de l'évaluation finale.