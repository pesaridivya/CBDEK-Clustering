# ------------------- LIBRARIES -------------------
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, accuracy_score
from sklearn.datasets import make_blobs
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN, KMeans
from scipy.spatial.distance import cdist
from collections import defaultdict, Counter

# ------------------- DATASET SETUP -------------------
X1, _ = make_blobs(n_samples=200, centers=[(0, 4)], cluster_std=0.5, random_state=1)
X2, _ = make_blobs(n_samples=200, centers=[(4, 4)], cluster_std=0.5, random_state=2)
X3, _ = make_blobs(n_samples=200, centers=[(2, 0)], cluster_std=0.8, random_state=3)
X4a, _ = make_blobs(n_samples=100, centers=[(6, 4)], cluster_std=0.4, random_state=4)
X4b, _ = make_blobs(n_samples=100, centers=[(6, 1.5)], cluster_std=0.4, random_state=5)
bridge = np.array([[6, y] for y in np.linspace(1.5, 4, 20)])
X = np.vstack([X1, X2, X3, X4a, X4b, bridge])
y_true = np.array([0]*200 + [1]*200 + [2]*200 + [3]*100 + [4]*100 + [5]*20)

# ------------------- PLOTTING SETUP -------------------
fig, axs = plt.subplots(3, 3, figsize=(15, 12))
axs = axs.flatten()
plot_index = 0

def plot_clusters(ax, X, labels, title):
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='rainbow', s=15)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])

def compute_metrics(y_true, y_pred, name):
    if len(set(y_pred)) < 2 or np.all(y_pred == -1):
        ari = nmi = acc = 0
    else:
        ari = adjusted_rand_score(y_true, y_pred)
        nmi = normalized_mutual_info_score(y_true, y_pred)
        mode_map = {}
        for cluster in np.unique(y_pred):
            indices = np.where(y_pred == cluster)[0]
            true_labels = y_true[indices]
            if len(true_labels) == 0:
                continue
            most_common = Counter(true_labels).most_common(1)[0][0]
            for idx in indices:
                mode_map[idx] = most_common
        mapped = np.array([mode_map.get(i, -1) for i in range(len(y_pred))])
        acc = accuracy_score(y_true, mapped)
    print(f"{name}: ARI={ari:.4f}, NMI={nmi:.4f}, ACC={acc:.4f}")

# ------------------- 1. KMeans -------------------
y_kmeans = KMeans(n_clusters=6, random_state=42).fit_predict(X)
plot_clusters(axs[plot_index], X, y_kmeans, "KMeans")
compute_metrics(y_true, y_kmeans, "KMeans")
plot_index += 1

# ------------------- 2. DBSCAN -------------------
y_db = DBSCAN(eps=0.6, min_samples=5).fit_predict(X)
plot_clusters(axs[plot_index], X, y_db, "DBSCAN")
compute_metrics(y_true, y_db, "DBSCAN")
plot_index += 1

# ------------------- 3. DPC -------------------
def density_peaks(X, dc_percent=2):
    N = len(X)
    D = cdist(X, X)
    dc = np.percentile(D, dc_percent)
    rho = np.sum(np.exp(-(D / dc) ** 2), axis=1)
    delta = np.zeros(N)
    nneigh = np.zeros(N, dtype=int)
    for i in range(N):
        higher = np.where(rho > rho[i])[0]
        if len(higher) == 0:
            delta[i] = D[i].max()
            nneigh[i] = i
        else:
            delta[i] = D[i][higher].min()
            nneigh[i] = higher[D[i][higher].argmin()]
    gamma = rho * delta
    centers = np.argsort(-gamma)[:6]
    labels = -np.ones(N, dtype=int)
    for i, c in enumerate(centers):
        labels[c] = i
    for i in range(N):
        if labels[i] == -1:
            labels[i] = labels[nneigh[i]]
    return labels

y_dpc = density_peaks(X)
plot_clusters(axs[plot_index], X, y_dpc, "DPC")
compute_metrics(y_true, y_dpc, "DPC")
plot_index += 1

# ------------------- 4. SNN-DPC -------------------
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
    centers = np.argsort(-gamma)[:6]
    labels = -np.ones(len(X), dtype=int)
    for i, c in enumerate(centers):
        labels[c] = i
    for i in range(len(X)):
        if labels[i] == -1:
            labels[i] = labels[nneigh[i]]
    return labels

y_snndpc = snn_dpc(X)
plot_clusters(axs[plot_index], X, y_snndpc, "SNN-DPC")
compute_metrics(y_true, y_snndpc, "SNN-DPC")
plot_index += 1

# ------------------- 5. BP -------------------
def bp_clustering(X, k=10):
    D = cdist(X, X)
    rho = np.sum(np.exp(-(D / np.percentile(D, 2)) ** 2), axis=1)
    boundary = np.percentile(rho, 30)
    labels = (rho > boundary).astype(int)
    return labels

y_bp = bp_clustering(X)
plot_clusters(axs[plot_index], X, y_bp, "BP")
compute_metrics(y_true, y_bp, "BP")
plot_index += 1

# ------------------- 6. ROBP -------------------
def robp(X, k=10):
    rho = np.sum(NearestNeighbors(n_neighbors=k).fit(X).kneighbors_graph(X).toarray(), axis=1)
    threshold = np.percentile(rho, 50)
    labels = (rho > threshold).astype(int)
    return labels

y_robp = robp(X)
plot_clusters(axs[plot_index], X, y_robp, "ROBP")
compute_metrics(y_true, y_robp, "ROBP")
plot_index += 1

# ------------------- 7. SNNC -------------------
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

y_snnc = snnc(X)
plot_clusters(axs[plot_index], X, y_snnc, "SNNC")
compute_metrics(y_true, y_snnc, "SNNC")
plot_index += 1

# ------------------- 8. CBDEK (Improved) -------------------
def cbdek(X, k=20, EP_percentile=45, eps_angle=25):
    N = len(X)
    nbrs = NearestNeighbors(n_neighbors=k+1).fit(X)
    distances, indices = nbrs.kneighbors(X)
    indices = indices[:, 1:]

    angle_bins = 8
    angles = np.zeros((N, angle_bins))
    for i in range(N):
        vectors = X[indices[i]] - X[i]
        thetas = np.arctan2(vectors[:, 1], vectors[:, 0])
        bin_indices = ((thetas + np.pi) / (2 * np.pi) * angle_bins).astype(int) % angle_bins
        for b in bin_indices:
            angles[i, b] += 1
        angles[i] /= k
    entropy = -np.sum(angles * np.log(angles + 1e-10), axis=1)

    EP_thresh = np.percentile(entropy, EP_percentile)
    border_mask = entropy <= EP_thresh
    border_points = np.where(border_mask)[0]

    labels = -np.ones(N, dtype=int)
    current_cluster = 0
    for i in border_points:
        if labels[i] != -1:
            continue
        labels[i] = current_cluster
        stack = [i]
        while stack:
            pt = stack.pop()
            for nbr in indices[pt]:
                if not border_mask[nbr] or labels[nbr] != -1:
                    continue
                angle_diff = np.linalg.norm(angles[pt] - angles[nbr])
                if angle_diff < eps_angle / 100.0:
                    labels[nbr] = current_cluster
                    stack.append(nbr)
        current_cluster += 1

    for i in range(N):
        if labels[i] != -1:
            continue
        neighbor_labels = labels[indices[i]]
        neighbor_labels = neighbor_labels[neighbor_labels != -1]
        if len(neighbor_labels) > 0:
            labels[i] = Counter(neighbor_labels).most_common(1)[0][0]

    return labels

y_cbdek = cbdek(X, k=20, EP_percentile=40, eps_angle=15)

plot_clusters(axs[plot_index], X, y_cbdek, "CBDEK ")
compute_metrics(y_true, y_cbdek, "CBDEK ")
plot_index += 1

# ------------------- 9. CPC -------------------
def cpc(X, radius=0.8):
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

y_cpc = cpc(X)
plot_clusters(axs[plot_index], X, y_cpc, "CPC")
compute_metrics(y_true, y_cpc, "CPC")

plt.tight_layout()
plt.show()
