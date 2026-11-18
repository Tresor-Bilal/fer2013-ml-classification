from src.data_loader import (
    count_images,
    show_sample_images,
    plot_emotion_distribution,
    load_dataset
)
from src.preprocessing import flatten_images, normalize_images, split_dataset
from src.dimensionality import apply_pca
from src.training import train_model, optimize_model
from src.evaluation import evaluate_model, show_classification_report, show_confusion_matrix


def run_pipeline():
    # Compter les images d'entraînement et de test
    print("--- Train dataset ---")
    count_images("data/fer2013/train")

    print("\n--- Test dataset ---")
    count_images("data/fer2013/test")

    # Visualiser les images et la répartition des émotions
    print("\n--- Visualisation des images ---")
    show_sample_images("data/fer2013/train")

    print("\n--- Répartition des émotions ---")
    plot_emotion_distribution("data/fer2013/train")

    # Charger les données d'entraînement
    print("\n--- Chargement des données ---")
    X_train, y_train = load_dataset("data/fer2013/train")

    print("Dimensions de X_train :", X_train.shape)
    print("Dimensions de y_train :", y_train.shape)
    print("Première étiquette :", y_train[0])

    # Aplatir les images
    print("\n--- Aplatissement des images ---")
    X_train_flat = flatten_images(X_train)

    print("Dimensions avant :", X_train.shape)
    print("Dimensions après :", X_train_flat.shape)

    # Normaliser les images
    print("\n--- Normalisation des images ---")
    X_train_normalized = normalize_images(X_train_flat)

    print("Dimensions :", X_train_normalized.shape)
    print("Valeur minimale :", X_train_normalized.min())
    print("Valeur maximale :", X_train_normalized.max())
    print("Type des données :", X_train_normalized.dtype)

    # Séparer les données d'entraînement et de validation
    print("\n--- Séparation des données ---")
    X_train_final, X_val, y_train_final, y_val = split_dataset(
        X_train_normalized, y_train
    )

    print("X_train :", X_train_final.shape)
    print("X_val :", X_val.shape)
    print("y_train :", y_train_final.shape)
    print("y_val :", y_val.shape)

    # Préparer les données de test
    print("\n--- Préparation des données de test ---")
    X_test, y_test = load_dataset("data/fer2013/test")

    X_test_flat = flatten_images(X_test)
    X_test_normalized = normalize_images(X_test_flat)

    print("X_test :", X_test_normalized.shape)
    print("y_test :", y_test.shape)

    # Réduire la dimension des données avec la PCA
    print("\n--- Réduction de dimensionnalité avec PCA ---")
    X_train_pca, X_val_pca, X_test_pca, pca = apply_pca(
        X_train_final, X_val, X_test_normalized
    )

    print("X_train :", X_train_pca.shape)
    print("X_val :", X_val_pca.shape)
    print("X_test :", X_test_pca.shape)
    print("Variance expliquée :", pca.explained_variance_ratio_.sum())

    # Entraîner le premier modèle
    print("\n--- Entraînement du modèle ---")
    model = train_model(X_train_pca, y_train_final)

    print("Entraînement terminé !")
    print("Classes reconnues :", model.classes_)
    print("Dimensions des coefficients :", model.coef_.shape)

    # Évaluer le premier modèle
    print("\n--- Évaluation sur les données de validation ---")
    accuracy = evaluate_model(model, X_val_pca, y_val)
    accuracy_train = evaluate_model(model, X_train_pca, y_train_final)

    print(f"Accuracy validation : {accuracy * 100:.2f} %")
    print(f"Accuracy entraînement : {accuracy_train * 100:.2f} %")

    print("\n--- Rapport de classification ---")
    show_classification_report(model, X_val_pca, y_val)

    # Optimiser le modèle avec GridSearchCV
    print("\n--- Optimisation avec GridSearchCV ---")
    grid_search = optimize_model(X_train_final, y_train_final)

    print("Meilleurs paramètres :", grid_search.best_params_)
    print(f"Meilleur score CV : {grid_search.best_score_:.4f}")

    # Afficher les résultats de la validation croisée
    print("\n--- Résultats de la validation croisée ---")

    for params, score in zip(
        grid_search.cv_results_["params"],
        grid_search.cv_results_["mean_test_score"]
    ):
        print(f"C = {params['model__C']} : Macro F1 = {score:.4f}")

    # Évaluer le modèle optimisé
    best_model = grid_search.best_estimator_

    print("\n--- Évaluation du modèle optimisé ---")
    accuracy_optimized = evaluate_model(best_model, X_val, y_val)

    print(f"Accuracy validation : {accuracy_optimized * 100:.2f} %")
    show_classification_report(best_model, X_val, y_val)

    # Enregistrer la matrice de confusion du modèle optimisé
    print("\n--- Matrice de confusion ---")
    show_confusion_matrix(best_model, X_val, y_val)

    print("Matrice enregistrée dans outputs/figures/confusion_matrix.png")


    # Évaluer le modèle final sur les données de test
    print("\n--- Évaluation finale sur les données de test ---")

    accuracy_test = evaluate_model(best_model, X_test_normalized, y_test)

    print(f"Accuracy test : {accuracy_test * 100:.2f} %")

    print("\n--- Rapport de classification sur le test ---")
    show_classification_report(best_model, X_test_normalized, y_test)


    # Enregistrer la matrice de confusion du test
    print("\n--- Matrice de confusion sur le test ---")

    show_confusion_matrix(
        best_model,
        X_test_normalized,
        y_test,
        filename="confusion_matrix_test.png",
        title="Matrice de confusion - Test"
    )

    print("Matrice enregistrée dans outputs/figures/confusion_matrix_test.png")



