"""K-Means และการเลือกจำนวนกลุ่ม k"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

RANDOM_STATE = 42


def run_kmeans(X, k, n_init=10, init="k-means++", max_iter=300, algorithm="lloyd"):
    model = KMeans(
        n_clusters=k,
        n_init=n_init,
        init=init,
        max_iter=max_iter,
        algorithm=algorithm,
        random_state=RANDOM_STATE,
    )
    labels = model.fit_predict(X)
    return model, labels


def scan_k(X, k_range=range(2, 11)):
    """คำนวณ inertia (elbow) และ silhouette สำหรับแต่ละ k"""
    rows = []
    for k in k_range:
        model, labels = run_kmeans(X, k)
        rows.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(X, labels),
            }
        )
    return pd.DataFrame(rows)


def pca_2d(X):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Z = pca.fit_transform(X)
    return Z, pca.explained_variance_ratio_
