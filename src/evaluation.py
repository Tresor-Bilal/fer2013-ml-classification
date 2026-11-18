from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from pathlib import Path
import matplotlib.pyplot as plt


# Calculer l'accuracy du modèle
def evaluate_model(model, X_val, y_val):
    y_pred = model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)

    return accuracy

# Afficher les performances pour chaque émotion
def show_classification_report(model, X_val, y_val):
    y_pred = model.predict(X_val)

    print(classification_report(y_val, y_pred, zero_division=0))


def show_confusion_matrix(model, X, y, filename="confusion_matrix.png", title="Matrice de confusion - Modèle optimisé"):
    # Calculer et enregistrer la matrice de confusion
    y_pred = model.predict(X)

    labels = model.classes_
    matrix = confusion_matrix(y, y_pred, labels=labels)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    display.plot(ax=ax, cmap="Blues", values_format="d")

    plt.title(title)
    plt.tight_layout()

    output_path = Path("outputs/figures")
    output_path.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_path / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
