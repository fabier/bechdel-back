#### BOOSTING CLASSIFIER -> basé sur l'article de recherche (Frank & Hall, 2001)

# Déf d'une nouvelle classe de modèle avec les méthodes classiques (fit, predict, predict_proba)
import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier


class OrdinalCascadeClassifier(BaseEstimator):
    """
    Classification ordinale en cascade (Frank & Hall) :
    Entraîne K-1 classifieurs binaires pour estimer P(y > k),
    puis déduit les probabilités de chaque classe ordonnée.
    """

    def __init__(self, base_estimator=None):
        self.base_estimator = base_estimator

    def fit(self, X, y):
        self.classes_ = np.sort(np.unique(y))
        self.estimators_ = []
        base = (
            self.base_estimator if self.base_estimator is not None else HistGradientBoostingClassifier(random_state=42)
        )

        # On entraîne un classifieur binaire pour chaque seuil k (y > 0, y > 1, y > 2)
        for k in self.classes_[:-1]:
            y_binary = (y > k).astype(int)
            clf = clone(base)
            clf.fit(X, y_binary)
            self.estimators_.append(clf)
        return self

    def predict_proba(self, X):
        # Probabilités cumulées P(y > k) pour k = 0, 1, 2
        cum_probs = np.column_stack([clf.predict_proba(X)[:, 1] for clf in self.estimators_])
        # On force la monotonie P(y > 0) >= P(y > 1) >= P(y > 2)
        cum_probs = np.minimum.accumulate(cum_probs, axis=1)

        # Reconstruction des probabilités de chaque classe [P(0), P(1), P(2), P(3)]
        n_samples = X.shape[0]
        probs = np.zeros((n_samples, len(self.classes_)))
        probs[:, 0] = 1.0 - cum_probs[:, 0]
        for i in range(1, len(self.classes_) - 1):
            probs[:, i] = cum_probs[:, i - 1] - cum_probs[:, i]
        probs[:, -1] = cum_probs[:, -1]

        return np.clip(probs, 0.0, 1.0)

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
