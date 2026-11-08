from sklearn.model_selection import train_test_split

# Transformer chaque image en un vecteur de pixels
def flatten_images(X):
    return X.reshape(X.shape[0], -1)

# Ramener les valeurs des pixels entre 0 et 1
def normalize_images(X):
    return X.astype("float32") / 255.0

# Séparer les données en entraînement et validation
def split_dataset(X, y):
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )