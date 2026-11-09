from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline


# Entraîner le modèle de régression logistique
def train_model(X_train, y_train):
    model = LogisticRegression(
        solver="lbfgs",
        C=1.0,
        max_iter=1000
    )

    model.fit(X_train, y_train)

    return model

# Rechercher la meilleure valeur de C avec validation croisée
def optimize_model(X_train, y_train):
    pipeline = Pipeline([
        ("pca", PCA(n_components=100, random_state=42)),
        ("model", LogisticRegression(
            solver="lbfgs",
            max_iter=1000
        ))
    ])

    param_grid = {
        "model__C": [0.01, 0.1, 1, 10, 100]
    }

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="f1_macro",
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    return grid_search