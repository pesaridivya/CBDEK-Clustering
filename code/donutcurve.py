import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.datasets import make_moons
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist
from collections import Counter
import pandas as pd

# Load Donutcurves dataset (Two Moons)
X, y_true = make_moons(n_samples=500, noise=0.05, random_state=42)

def compute_metrics(y_true, y_pred):
    ari = metrics.adjusted_rand_score(y_true, y_pred)
    nmi = metrics.normalized_mutual_info_score(y_true, y_pred)
    mode_map = Counter()
    for i in set(y_pred):
        true_labels = y_true[y_pred == i]
        if len(true_labels) > 0:
            mode_label = Counter(true_labels).most_common(1)[0][0]
            for j in np.where(y_pred == i)[0]:
                mode_map[j] = mode_label
    mapped = np.array([mode_map.get(i, -1) for i in range(len(y_pred))])
    acc = metrics.accuracy_score(y_true, mapped)
    return ari, nmi, acc

results = {}
labels_dict = {}

# 1. KMeans
kmeans = KMeans(n_clusters=2, random_state=0).fit(X)
labels_dict["KMeans"] = kmeans.labels_
results["KMeans"] = compute_metrics(y_true, kmeans.labels_)

# 2. DBSCAN
dbscan = DBSCAN(eps=0.3, min_samples=5).fit(X)
labels_dict["DBSCAN"] = dbscan.labels_
results["DBSCAN"] = compute_metrics(y_true, dbscan.labels_)

# 3. SNN-DPC
def snn_similarity(X, k=10):
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    knn_graph = nbrs.kneighbors(return_distance=False)
    N = len(X)
    sim = np.zeros((N, N))
    for i in range(N):
        for j in knn_graph[i]:
            if i == j:
                continue
            common = len(set(knn_graph[i]) & set(knn_graph[j]))
            sim[i][j] = common / k
    return sim

def snn_dpc(X, k=10):
    sim = snn_similarity(X, k)
    rho = sim.sum(axis=1)
    delta = np.zeros(len(X))
    nneigh = np.zeros(len(X), dtype=int)
    for i in range(len(X)):
        higher = np.where(rho > rho[i])[0]
        if len(higher) == 0:
            delta[i] = sim[i].min()
            nneigh[i] = i
        else:
            delta[i] = sim[i][higher].max()
            nneigh[i] = higher[sim[i][higher].argmax()]
    gamma = rho * delta
    centers = np.argsort(-gamma)[:2]
    labels = -np.ones(len(X), dtype=int)
    for i, c in enumerate(centers):
        labels[c] = i
    for i in range(len(X)):
        if labels[i] == -1:
            labels[i] = labels[nneigh[i]]
    return labels

labels_dict["SNN-DPC"] = snn_dpc(X, k=15)
results["SNN-DPC"] = compute_metrics(y_true, labels_dict["SNN-DPC"])

# 4. CBDEK
def cbdek(X, k=25, EP_percentile=30, eps_angle=10):
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X)
    distances, indices = nbrs.kneighbors(X)
    distances = distances[:, 1:]
    indices = indices[:, 1:]
    norm_dists = distances / (np.sum(distances, axis=1, keepdims=True) + 1e-10)
    entropy = -np.sum(norm_dists * np.log(norm_dists + 1e-10), axis=1)
    EP = np.percentile(entropy, EP_percentile)
    border_mask = entropy < EP
    border_indices = np.where(border_mask)[0]
    border_points = X[border_mask]
    labels = -np.ones(len(X), dtype=int)
    cluster_id = 0
    for i in range(len(border_points)):
        if labels[border_indices[i]] != -1:
            continue
        labels[border_indices[i]] = cluster_id
        for j in range(i + 1, len(border_points)):
            if labels[border_indices[j]] != -1:
                continue
            v1 = X[indices[border_indices[i]][0]] - border_points[i]
            v2 = X[indices[border_indices[j]][0]] - border_points[j]
            cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)
            angle = np.arccos(np.clip(cos_sim, -1.0, 1.0)) * 180 / np.pi
            if angle < eps_angle:
                labels[border_indices[j]] = cluster_id
        cluster_id += 1
    for i in range(len(X)):
        if labels[i] == -1:
            neighbor_labels = labels[indices[i]]
            neighbor_labels = neighbor_labels[neighbor_labels != -1]
            if len(neighbor_labels) > 0:
                labels[i] = Counter(neighbor_labels).most_common(1)[0][0]
    return labels

labels_dict["CBDEK"] = cbdek(X)
results["CBDEK"] = compute_metrics(y_true, labels_dict["CBDEK"])

# 5. BP
def bp_clustering(X, k=10):
    D = cdist(X, X)
    rho = np.sum(np.exp(-(D / np.percentile(D, 2)) ** 2), axis=1)
    boundary = np.percentile(rho, 30)
    labels = (rho > boundary).astype(int)
    return labels

labels_dict["BP"] = bp_clustering(X)
results["BP"] = compute_metrics(y_true, labels_dict["BP"])

# 6. ROBP
def robp(X, k=10):
    rho = np.sum(NearestNeighbors(n_neighbors=k).fit(X).kneighbors_graph(X).toarray(), axis=1)
    threshold = np.percentile(rho, 50)
    labels = (rho > threshold).astype(int)
    return labels

labels_dict["ROBP"] = robp(X)
results["ROBP"] = compute_metrics(y_true, labels_dict["ROBP"])

# 7. SNNC
def snnc(X, k=10):
    snn = snn_similarity(X, k)
    labels = -np.ones(len(X), dtype=int)
    cluster_id = 0
    for i in range(len(X)):
        if labels[i] != -1:
            continue
        neighbors = np.where(snn[i] > 0.3)[0]
        if len(neighbors) < 3:
            continue
        labels[i] = cluster_id
        for j in neighbors:
            if labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1
    return labels

labels_dict["SNNC"] = snnc(X)
results["SNNC"] = compute_metrics(y_true, labels_dict["SNNC"])

# 8. CDC
def cdc(X, k=10):
    nbrs = NearestNeighbors(n_neighbors=k).fit(X)
    distances, indices = nbrs.kneighbors(X)
    avg_dists = distances.mean(axis=1)
    Q1 = np.percentile(avg_dists, 25)
    Q3 = np.percentile(avg_dists, 75)
    IQR = Q3 - Q1
    low = Q1 - 1.5 * IQR
    high = Q3 + 1.5 * IQR
    border_mask = (avg_dists < low) | (avg_dists > high)
    labels = -np.ones(len(X), dtype=int)
    cluster_id = 0
    for i in range(len(X)):
        if not border_mask[i] or labels[i] != -1:
            continue
        labels[i] = cluster_id
        for j in indices[i]:
            if border_mask[j]:
                labels[j] = cluster_id
        cluster_id += 1
    for i in range(len(X)):
        if labels[i] == -1:
            neighbor_labels = labels[indices[i]]
            neighbor_labels = neighbor_labels[neighbor_labels != -1]
            if len(neighbor_labels) > 0:
                labels[i] = Counter(neighbor_labels).most_common(1)[0][0]
    return labels

labels_dict["CDC"] = cdc(X)
results["CDC"] = compute_metrics(y_true, labels_dict["CDC"])

# 9. CPC
def cpc(X, radius=0.3):
    labels = -np.ones(len(X), dtype=int)
    cluster_id = 0
    for i in range(len(X)):
        if labels[i] != -1:
            continue
        neighbors = np.where(np.linalg.norm(X - X[i], axis=1) < radius)[0]
        if len(neighbors) < 3:
            continue
        labels[neighbors] = cluster_id
        cluster_id += 1
    return labels

labels_dict["CPC"] = cpc(X)
results["CPC"] = compute_metrics(y_true, labels_dict["CPC"])

# ----------------- DISPLAY RESULTS -----------------
df = pd.DataFrame(results, index=["ARI", "NMI", "ACC"]).T
print(df)

# ----------------- PLOT RESULTS -----------------
fig, axs = plt.subplots(3, 3, figsize=(15, 12))
axs = axs.flatten()
for ax, (name, labels) in zip(axs, labels_dict.items()):
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='rainbow', s=15)
    ax.set_title(name)
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()
