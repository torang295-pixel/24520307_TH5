import numpy as np
from k_mean import KMeans

np.random.seed(42)
cov = [[1, 0], [0, 1]]

X1 = np.random.multivariate_normal([2, 2], cov, size=200)
X2 = np.random.multivariate_normal([8, 3], cov, size=200)
X3 = np.random.multivariate_normal([3, 6], cov, size=200)
X = np.vstack((X1, X2, X3))

print("Dataset shape:", X.shape)
for seed in [0, 1, 2, 3, 4]:
    model = KMeans(K=3, max_iters=100, random_state=seed).fit(X)
    counts = np.bincount(model.labels, minlength=3)
    print(f"seed={seed} | inertia={model.inertia:7.2f} | counts={counts} | centroids={np.round(model.centroids, 2).tolist()}")
