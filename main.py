from src.data_loader import (
    count_images,
    show_sample_images,
    plot_emotion_distribution
)


def main():
    # 1. Compter les images d'entraînement
    print("=== TRAIN DATASET ===")
    count_images("data/fer2013/train")

    # 2. Compter les images de test
    print("\n=== TEST DATASET ===")
    count_images("data/fer2013/test")

    # 3. Visualiser les images des sept émotions
    print("\n=== VISUALISATION DES IMAGES ===")
    show_sample_images("data/fer2013/train")

    # 4. Afficher la répartition des émotions
    print("\n=== REPARTITION DES EMOTIONS ===")
    plot_emotion_distribution("data/fer2013/train")


if __name__ == "__main__":
    main()