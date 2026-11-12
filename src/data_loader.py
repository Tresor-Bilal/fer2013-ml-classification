from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np


def count_images(dataset_path):
    dataset_path = Path(dataset_path)

    for emotion_folder in sorted(dataset_path.iterdir()):
        if emotion_folder.is_dir():
            images = [
                file for file in emotion_folder.iterdir()
                if file.suffix.lower() in (".jpg", ".jpeg", ".png")
            ]

            print(f"{emotion_folder.name}: {len(images)} images")


def show_sample_images(dataset_path):
    dataset_path = Path(dataset_path)

    fig, axes = plt.subplots(1, 7, figsize=(15, 3))

    for ax, emotion_folder in zip(axes, sorted(dataset_path.iterdir())):
        if emotion_folder.is_dir():
            images = [
                file for file in emotion_folder.iterdir()
                if file.suffix.lower() in (".jpg", ".jpeg", ".png")
            ]

            if images:
                image = Image.open(images[0])

                ax.imshow(image, cmap="gray")
                ax.set_title(emotion_folder.name)
                ax.axis("off")

                print(f"{emotion_folder.name}: {image.size}, {image.mode}")

    plt.tight_layout()

    # Enregistrer les exemples d'images
    output_path = Path("outputs/figures")
    output_path.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path / "sample_images.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_emotion_distribution(dataset_path):
    dataset_path = Path(dataset_path)

    emotions = []
    counts = []

    for emotion_folder in sorted(dataset_path.iterdir()):
        if emotion_folder.is_dir():
            images = [
                file for file in emotion_folder.iterdir()
                if file.suffix.lower() in (".jpg", ".jpeg", ".png")
            ]

            emotions.append(emotion_folder.name)
            counts.append(len(images))

    plt.figure(figsize=(10, 5))
    plt.bar(emotions, counts)

    plt.title("Répartition des émotions - FER2013 (Train)")
    plt.xlabel("Émotions")
    plt.ylabel("Nombre d'images")

    plt.tight_layout()

    # Enregistrer la distribution des émotions
    output_path = Path("outputs/figures")
    output_path.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path / "emotion_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()


# Charger les images et leurs étiquettes
def load_dataset(dataset_path):
    dataset_path = Path(dataset_path)

    X = []
    y = []

    for emotion_folder in sorted(dataset_path.iterdir()):
        if emotion_folder.is_dir():
            for image_path in sorted(emotion_folder.iterdir()):
                if image_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    with Image.open(image_path) as image:
                        image = image.convert("L")
                        X.append(np.array(image))

                    y.append(emotion_folder.name)

    return np.array(X), np.array(y)
