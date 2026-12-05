import numpy as np


class KMeans:
    def __init__(self, K: int, max_iters: int = 100, random_state: int | None = None) -> None:
        self.K = K
        self.max_iters = max_iters
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.inertia = None

    def init_centroids(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.random_state)
        return X[rng.choice(X.shape[0], self.K, replace=False)].astype(float)

    def has_converged(self, centroids: np.ndarray, new_centroids: np.ndarray) -> bool:
        return np.allclose(centroids, new_centroids)

    def update_centroids(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        new_centroids = []
        for i in range(self.K):
            points = X[labels == i]
            new_centroids.append(points.mean(axis=0) if len(points) > 0 else self.centroids[i])
        return np.array(new_centroids)

    def assign_labels(self, X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        return np.argmin(distances, axis=1)

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=float)
        self.centroids = self.init_centroids(X)

        for _ in range(self.max_iters):
            self.labels = self.assign_labels(X, self.centroids)
            new_centroids = self.update_centroids(X, self.labels)
            converged = self.has_converged(self.centroids, new_centroids)
            self.centroids = new_centroids
            if converged:
                break

        self.labels = self.assign_labels(X, self.centroids)
        self.inertia = float(np.sum((X - self.centroids[self.labels]) ** 2))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.assign_labels(np.asarray(X, dtype=float), self.centroids)
