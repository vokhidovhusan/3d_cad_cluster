import numpy as np
import os
#   Load
def load_pkl(cad_vectors, print_v = False):
    import pickle
    with open(cad_vectors, "rb") as f:
        cad_vectors = pickle.load(f)        
        if print_v:
            print("Number of vectors", len(cad_vectors))            
            first_key, first_value = next(iter(cad_vectors.items()))            
            print("First vector:", first_key)
            print(first_value, first_value.shape,) 
        return cad_vectors

def cluster_kmeans(X):
    from sklearn.cluster import KMeans
    # Choose number of clusters (k)
    k = 3
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X)    
    return labels

def cluster_agglomerative(X):
    from sklearn.cluster import AgglomerativeClustering
    cluster = AgglomerativeClustering(n_clusters=3)
    labels = cluster.fit_predict(X)    
    return labels


def cluster_dbscan(X):
    from sklearn.cluster import DBSCAN
    # eps = neighborhood size, min_samples = minimum points to form a cluster
    cluster = DBSCAN(eps=0.5, min_samples=2)
    labels = cluster.fit_predict(X)    
    return labels

def visualize_cluster(X, labels, save_path = None):
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt

    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X)

    plt.scatter(X_2d[:,0], X_2d[:,1], c=labels, cmap='rainbow')
    plt.title("CAD Model Clusters")
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    

def visualize_cluster_ids(X, labels, ids):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    X_2d = PCA(n_components=2).fit_transform(X)

    for i, id in enumerate(ids):
        plt.text(X_2d[i,0], X_2d[i,1], id[:6])

    plt.scatter(X_2d[:,0], X_2d[:,1], c=labels, cmap="tab10")
    plt.show()

def cluster_by_id(ids, labels):
    from collections import defaultdict
    clusters = defaultdict(list)
    for model_id, label in zip(ids, labels):
        clusters[int(label)].append(model_id)

    for label, ids in clusters.items():
        print(f"\nCluster {label}:")
        for id in ids:
            print("  ", id)
    return dict(clusters)

def save_cluster(clusters, path = "cad_clusters.json"):
    import json
    print(path)
    with open(path, "w") as f:
        json.dump(clusters, f, indent=2)


def accuracy_check_score(X, labels):
    n_samples = X.shape[0]
    n_clusters = len(set(labels))
    if n_samples < 3 or n_clusters < 2 or n_clusters >= n_samples:
        print("Not enough samples/clusters to compute metrics.")
        return

    from sklearn.metrics import silhouette_score        
    from sklearn.metrics import davies_bouldin_score
    from sklearn.metrics import calinski_harabasz_score

    sil_score = silhouette_score(X, labels) 
    # Range: -1 to 1, 1 → well-clustered, 0 → on the boundary, -1 → likely misclustered
    print("Silhouette Score:", sil_score)
            
    db_score = davies_bouldin_score(X, labels)
    # Lower is better
    print("Davies-Bouldin Index:", db_score)    
    
    # Higher is better.
    ch_score = calinski_harabasz_score(X, labels)
    print("Calinski-Harabasz Score:", ch_score)

dataset_name = "DTS_pull_together"
os.makedirs(f"results/{dataset_name}", exist_ok=True)

# load the vectors
vectors_dic = load_pkl(f"datasets/{dataset_name}.pkl", True)
ids = list(vectors_dic.keys())
X = np.stack([vectors_dic[id] for id in ids])
print(X)

n_samples = X.shape[0]
print("Number of samples: ", n_samples)

labels1 = cluster_kmeans(X)
accuracy_check_score(X, labels1)
clusters = cluster_by_id(ids, labels1)
save_cluster(clusters, f"results/{dataset_name}/cluster_kmeans.json")
visualize_cluster(X, labels1, f"results/{dataset_name}/cluster_kmeans.png")
# visualize_cluster_ids(X, labels1, ids)

labels2 = cluster_agglomerative(X)
accuracy_check_score(X, labels2)
clusters2 = cluster_by_id(ids, labels2)
save_cluster(clusters2, f"results/{dataset_name}/cluster_agglomerative.json")
visualize_cluster(X, labels2, f"results/{dataset_name}/cluster_agglomerative.png")
# visualize_cluster_ids(X, labels2, ids)

labels3 = cluster_dbscan(X)
accuracy_check_score(X, labels3)
clusters3 = cluster_by_id(ids, labels2)
save_cluster(clusters3, f"results/{dataset_name}/cluster_dbscan.json")
visualize_cluster(X, labels3, f"results/{dataset_name}/cluster_dbscan.png")
# visualize_cluster_ids(X, labels3, ids)