import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

# 1. Generate synthetic data (Two interleaving half circles)
X, y = make_moons(n_samples=200, noise=0.1, random_state=42)

# 2. Standardize features (DBSCAN is distance-dependent)
X = StandardScaler().fit_transform(X)

# 3. Apply DBSCAN
# eps: distance to neighbors, min_samples: MinPts
db = DBSCAN(eps=0.3, min_samples=5)
clusters = db.fit_predict(X)

# 4. Visualization
plt.figure(figsize=(8, 6))
unique_labels = set(clusters)
colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, len(unique_labels))]

for k, col in zip(unique_labels, colors):
    if k == -1:
        # Black used for noise.
        col = [0, 0, 0, 1]

    class_member_mask = (clusters == k)
    xy = X[class_member_mask]
    plt.plot(xy[:, 0], xy[:, 1], 'o', markerfacecolor=tuple(col),
             markeredgecolor='k', markersize=8, label=f'Cluster {k}' if k != -1 else 'Noise')

plt.title('DBSCAN Clustering Implementation')
plt.xlabel('Feature 1 (Standardized)')
plt.ylabel('Feature 2 (Standardized)')
plt.legend()
plt.show()

# Print cluster stats
n_clusters_ = len(set(clusters)) - (1 if -1 in clusters else 0)
n_noise_ = list(clusters).count(-1)
print(f"Estimated number of clusters: {n_clusters_}")
print(f"Estimated number of noise points: {n_noise_}")