from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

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
    plt.show()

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
    plt.show()