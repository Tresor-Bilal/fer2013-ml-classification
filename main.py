from src.data_loader import (
    count_images,
    show_sample_images,
    plot_emotion_distribution,
    load_dataset
)
from src.preprocessing import flatten_images, normalize_images, split_dataset
from src.dimensionality import apply_pca

def main():
    # Compter les images d'entraînement
    print("--- Train dataset ---")
    count_images("data/fer2013/train")

    # Compter les images de test
    print("\n--- Test dataset ---")
    count_images("data/fer2013/test")

    # Visualiser les images des sept émotions
    print("\n--- Visualisation des images ---")
    show_sample_images("data/fer2013/train")

    # Afficher la répartition des émotions
    print("\n--- Répartition des émotions ---")
    plot_emotion_distribution("data/fer2013/train")

    print("\n--- Chargement des données ---")

    X_train, y_train = load_dataset("data/fer2013/train")

    print("Dimensions de X_train :", X_train.shape)
    print("Dimensions de y_train :", y_train.shape)
    print("Première étiquette :", y_train[0])

    print("\n--- Aplatissement des images ---")

    X_train_flat = flatten_images(X_train)

    print("Dimensions avant :", X_train.shape)
    print("Dimensions après :", X_train_flat.shape)

    print("\n--- Normalisation des images ---")

    X_train_normalized = normalize_images(X_train_flat)

    print("Dimensions :", X_train_normalized.shape)
    print("Valeur minimale :", X_train_normalized.min())
    print("Valeur maximale :", X_train_normalized.max())
    print("Type des données :", X_train_normalized.dtype)

    print("\n--- Séparation des données ---")

    X_train_final, X_val, y_train_final, y_val = split_dataset(
        X_train_normalized,
        y_train
    )

    print("X_train :", X_train_final.shape)
    print("X_val :", X_val.shape)
    print("y_train :", y_train_final.shape)
    print("y_val :", y_val.shape)

    print("\n--- Préparation des données de test ---")

    X_test, y_test = load_dataset("data/fer2013/test")

    X_test_flat = flatten_images(X_test)
    X_test_normalized = normalize_images(X_test_flat)

    print("X_test :", X_test_normalized.shape)
    print("y_test :", y_test.shape)

    print("\n--- Réduction de dimensionnalité avec PCA ---")

    X_train_pca, X_val_pca, X_test_pca, pca = apply_pca(
        X_train_final,
        X_val,
        X_test_normalized
    )

    print("X_train :", X_train_pca.shape)
    print("X_val :", X_val_pca.shape)
    print("X_test :", X_test_pca.shape)

    print("Variance expliquée :", pca.explained_variance_ratio_.sum())

    
if __name__ == "__main__":
    main()