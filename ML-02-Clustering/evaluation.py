"""ตัวชี้วัดคุณภาพ clustering ทั้งแบบภายใน (ไม่ใช้ป้าย) และแบบเทียบกับป้ายจริง"""
import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.metrics.cluster import contingency_matrix


def purity(y_true, y_pred):
    cm = contingency_matrix(y_true, y_pred)
    return cm.max(axis=0).sum() / cm.sum()


def internal_metrics(X, labels):
    return {
        "Silhouette": silhouette_score(X, labels),
        "Davies-Bouldin": davies_bouldin_score(X, labels),
        "Calinski-Harabasz": calinski_harabasz_score(X, labels),
    }


def external_metrics(y_true, labels):
    return {
        "ARI": adjusted_rand_score(y_true, labels),
        "NMI": normalized_mutual_info_score(y_true, labels),
        "Purity": purity(np.asarray(y_true), labels),
    }


def majority_baseline(y_true):
    """Purity ที่ได้ถ้าเดาคลาสที่มากที่สุดทั้งหมด ใช้เทียบว่า Purity สูงแค่เพราะสัดส่วนคลาสหรือไม่"""
    _, counts = np.unique(y_true, return_counts=True)
    return counts.max() / counts.sum()
