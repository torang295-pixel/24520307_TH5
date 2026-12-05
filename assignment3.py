import numpy as np
from k_mean import KMeans

np.random.seed(42)
cov1 = [[1, 0], [0, 1]]
cov2 = [[10, 0], [0, 1]]

X1 = np.random.multivariate_normal([2, 2], cov1, size=200)
X2 = np.random.multivariate_normal([8, 3], cov1, size=200)
X3 = np.random.multivariate_normal([3, 6], cov2, size=200)
X = np.vstack((X1, X2, X3))

model = KMeans(K=3, max_iters=100, random_state=0).fit(X)
print("Dataset shape:", X.shape)
print("Cluster counts:", np.bincount(model.labels, minlength=3))
print("Inertia:", round(model.inertia, 2))
print("Centroids:\n", np.round(model.centroids, 2))
