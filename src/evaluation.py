from sklearn.metrics import accuracy_score, classification_report

# Calculer l'accuracy du modèle
def evaluate_model(model, X_val, y_val):
    y_pred = model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)

    return accuracy

# Afficher les performances pour chaque émotion
def show_classification_report(model, X_val, y_val):
    y_pred = model.predict(X_val)

    print(classification_report(y_val, y_pred, zero_division=0))
