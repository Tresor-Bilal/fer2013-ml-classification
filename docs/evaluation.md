# Évaluation du modèle et analyse des erreurs

## Partie 6 — Évaluation sur les données de validation

### 1. Objectif

Cette étape consiste à évaluer les performances du modèle de régression logistique optimisé et à analyser ses erreurs de classification sur les données de validation.

L'évaluation repose sur l'accuracy, la précision, le rappel, le F1-score et la matrice de confusion.

### 2. Performances du modèle

Lors de la dernière exécution locale, le modèle initial obtient une accuracy de **37,03 %** sur les données de validation, contre **36,99 %** pour le modèle optimisé avec GridSearchCV.

La comparaison des F1-scores macro effectuée dans le notebook collectif donne :

- Modèle initial : **0,2819**.
- Modèle optimisé : **0,2816**.

Ces résultats montrent que l'optimisation n'apporte pas d'amélioration notable des performances sur les données de validation.

### 3. Matrice de confusion

Une matrice de confusion a été générée pour comparer les émotions réelles aux émotions prédites par le modèle optimisé.

Elle est enregistrée dans `outputs/figures/confusion_matrix.png`.

Les lignes représentent les émotions réelles et les colonnes les émotions prédites. Les valeurs situées sur la diagonale correspondent aux bonnes prédictions.

### 4. Analyse des erreurs

L'analyse de la matrice de validation met en évidence plusieurs observations :

- **Happy** est l'émotion la mieux reconnue en nombre, avec environ 71 % de rappel.
- **Disgust** est très peu reconnue, avec un rappel proche de 1 %.
- **Fear** et **sad** sont fréquemment confondues avec `happy`.
- Le modèle a tendance à prédire fréquemment l'émotion `happy`, même lorsque l'émotion réelle est différente.

Ces résultats montrent que les performances varient fortement selon les émotions.

---

## Partie 7 — Évaluation finale sur les données de test

### 1. Objectif

Cette dernière étape consiste à mesurer les performances du modèle optimisé sur les données de test indépendantes, qui n'ont pas été utilisées pour entraîner le modèle ni pour sélectionner ses hyperparamètres.

Le jeu de test FER2013 contient **7 178 images**, réparties entre les sept émotions.

### 2. Performances du modèle

Le modèle optimisé obtient les résultats suivants :

| Indicateur | Résultat |
|---|---|
| Accuracy test | **37,95 %** |
| F1-score macro | **0,29** |
| Précision macro | **0,37** |
| Rappel macro | **0,30** |
| F1-score pondéré | **0,35** |

L'accuracy sur les données de test est légèrement supérieure à celle obtenue sur les données de validation.

Cette différence ne signifie pas que le modèle s'est amélioré après l'entraînement, mais reflète les résultats obtenus sur deux ensembles d'images distincts.

### 3. Matrice de confusion

La matrice de confusion finale est enregistrée dans :

`outputs/figures/confusion_matrix_test.png`

Elle permet de visualiser les prédictions correctes et les erreurs de classification sur les 7 178 images de test.

### 4. Analyse des erreurs

Les résultats de la matrice de confusion montrent que :

- **Happy** est correctement reconnue sur 1 257 images parmi 1 774, soit environ 71 % de rappel.
- **Surprise** est correctement reconnue sur 389 images parmi 831, soit environ 47 %.
- **Neutral** est correctement reconnue sur 425 images parmi 1 233, soit environ 34 %.
- **Sad** est correctement reconnue sur 391 images parmi 1 247, soit environ 31 %.
- **Fear** est correctement reconnue sur 133 images parmi 1 024, soit environ 13 %.
- **Angry** est correctement reconnue sur 128 images parmi 958, soit environ 13 %.
- **Disgust** est correctement reconnue sur une seule image parmi 111.

Le modèle présente également une tendance importante à prédire l'émotion `happy` à la place d'autres émotions.

Par exemple :

- 390 images `neutral` sont prédites `happy`.
- 357 images `sad` sont prédites `happy`.
- 349 images `angry` sont prédites `happy`.
- 314 images `fear` sont prédites `happy`.

Ces confusions constituent une limite importante du modèle.

### 5. Limites du modèle

Plusieurs éléments peuvent contribuer aux difficultés rencontrées :

- Le déséquilibre entre les classes, notamment le faible nombre d'images de l'émotion `disgust`.
- La faible résolution des images (48 × 48 pixels).
- La difficulté à distinguer certaines expressions faciales.
- Les limites de la régression logistique pour reconnaître des caractéristiques visuelles complexes.

Ces facteurs constituent des explications possibles, mais leur influence exacte n'a pas été mesurée séparément.

### 6. Conclusion

L'évaluation finale confirme que la régression logistique permet de reconnaître certaines émotions, mais que ses performances restent limitées sur FER2013.

Le modèle atteint une accuracy de **37,95 %** sur les données de test et un F1-score macro d'environ **0,29**.

L'optimisation des hyperparamètres n'a pas apporté d'amélioration notable sur les données de validation.

Les matrices de confusion montrent notamment des difficultés importantes pour les émotions `disgust`, `fear` et `angry`, ainsi qu'une tendance à prédire fréquemment `happy`.

Ces résultats permettent de mieux comprendre les limites du modèle et constituent une base pour envisager de futures améliorations.