# Entraînement et optimisation du modèle

## 1. Entraînement du modèle — Phase 4

Après le prétraitement et la réduction de dimension avec la PCA, nous entraînons une régression logistique multinomiale pour classifier les images selon les sept émotions du dataset FER2013.

La fonction `train_model()` du fichier `src/training.py` utilise `LogisticRegression` de scikit-learn avec les paramètres suivants :

- `solver="lbfgs"` : méthode utilisée pour optimiser les coefficients du modèle.
- `C=1.0` : valeur initiale du paramètre de régularisation.
- `max_iter=1000` : nombre maximal d'itérations autorisées.

L'entraînement utilise les 22 967 images du jeu d'entraînement, représentées par 100 composantes principales après PCA.

### Première évaluation

Le modèle est évalué sur les données d'entraînement et de validation à l'aide des fonctions définies dans `src/evaluation.py`.

Les résultats obtenus lors de la dernière exécution locale sont les suivants :

| Indicateur | Résultat |
|---|---|
| Accuracy entraînement | 38,00 % |
| Accuracy validation | 37,03 % |
| Macro F1-score validation | Environ 0,28 |

Les performances sont proches entre l'entraînement et la validation, ce qui ne montre pas de surapprentissage important. Cependant, les résultats restent limités, notamment pour certaines émotions comme **disgust**, **fear** et **angry**.

## 2. Validation croisée et optimisation — Phase 5

Nous utilisons `GridSearchCV` pour rechercher une meilleure valeur du paramètre `C`.

La fonction `optimize_model()` du fichier `src/training.py` utilise un `Pipeline` contenant la PCA à 100 composantes et la régression logistique.

La recherche teste cinq valeurs de `C` avec une validation croisée à cinq folds. Le critère de sélection est le macro F1-score (`f1_macro`), afin de tenir compte des performances sur les sept émotions.

### Résultats de GridSearchCV

| Valeur de C | Macro F1 moyen |
|---|---|
| 0.01 | 0.2770 |
| 0.1 | 0.2866 |
| 1 | 0.2868 |
| 10 | 0.2868 |
| 100 | 0.2865 |

GridSearchCV a sélectionné **`C=10`**, avec un macro F1 moyen de **0,2868**.

Le modèle optimisé obtient une accuracy de **36,99 %** sur les données de validation.

Les valeurs de `C=1` et `C=10` donnent des scores très proches. Le choix de `C=10` correspond au meilleur score calculé avant arrondi.

## 3. Conclusion

L'optimisation du paramètre `C` n'a pas apporté d'amélioration notable par rapport au modèle initial. Les performances restent proches, malgré les différentes valeurs testées.

Le modèle reconnaît certaines émotions plus facilement que d'autres, notamment **happy** et **surprise**. Les émotions **disgust**, **fear** et **angry** restent difficiles à classifier.

Ces résultats correspondent à la dernière exécution locale du pipeline. L'évaluation finale sur les données de test est présentée séparément dans `docs/evaluation.md`.