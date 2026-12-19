# evaluation.py
# Step 4: ประเมินผล clustering
#   Internal metrics (ไม่ต้องใช้เฉลย):
#       - Silhouette score       (ยิ่งสูงยิ่งดี, -1 ถึง 1)
#       - Davies-Bouldin index   (ยิ่งต่ำยิ่งดี)
#       - Calinski-Harabasz      (ยิ่งสูงยิ่งดี)
#   External metrics (เทียบกับเฉลย Current_Job_Level: Entry / Mid / Senior):
#       - Adjusted Rand Index (ARI)
#       - Normalized Mutual Information (NMI)
#       - Purity
# รายละเอียดผลที่ได้:
#   k = 3: silhouette 0.459, Davies-Bouldin 0.755, Calinski-Harabasz 660,
#          ARI 0.558, NMI 0.687, purity 0.853
#          Entry และ Senior แยกได้ถูก 100% ส่วนที่ผิดทั้งหมดคือ Mid 70 คน ที่ถูกจัดไปกลุ่มเดียวกับ Senior
#   k = 2: silhouette สูงกว่า (0.487) แต่ ARI เพียง 0.147, NMI 0.318, purity 0.653
#          Silhouette สูงไม่ได้แปลว่ากลุ่มตรงกับระดับงาน เพราะ k = 2 ตัด Mid ออกเป็นสองส่วน
#   - เกณฑ์ภายใน (silhouette) และเกณฑ์เทียบเฉลย (ARI, NMI, purity) ให้ข้อสรุปต่างกัน
#     จึงดูทั้งสองกลุ่มร่วมกัน
# Input : results/edu_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv
#         results/crosstab_k3.csv
#         results/crosstab_k2.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score)
from k_mean import load_features

OUT_DIR = "results"


def purity_score(true_label, cluster):
    # แต่ละ cluster เลือก label จริงที่พบมากสุด แล้วนับจำนวนที่ถูก
    table = pd.crosstab(cluster, true_label)
    return table.max(axis=1).sum() / table.values.sum()


def evaluate(X, true_label, cluster, name):
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster),
        "ARI": adjusted_rand_score(true_label, cluster),
        "NMI": normalized_mutual_info_score(true_label, cluster),
        "purity": purity_score(true_label, cluster),
    }


if __name__ == "__main__":
    features, feature_cols = load_features()
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    # ใช้ feature ชุดเดียวกับ k_mean.py
    X = StandardScaler().fit_transform(features[feature_cols])
    label = result["label"]

    scores = []
    scores.append(evaluate(X, label, result["cluster_k3"], "KMeans k=3 vs Job Level"))
    scores.append(evaluate(X, label, result["cluster_k2"], "KMeans k=2 vs Job Level"))
    scores = pd.DataFrame(scores).round(4)
    scores.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    print("=== Evaluation ===")
    print(scores.to_string(index=False))

    # crosstab: job level จริง vs cluster
    order = ["Entry", "Mid", "Senior"]
    ct3 = pd.crosstab(result["label"], result["cluster_k3"]).reindex(order)
    ct2 = pd.crosstab(result["label"], result["cluster_k2"]).reindex(order)
    ct3.to_csv(os.path.join(OUT_DIR, "crosstab_k3.csv"))
    ct2.to_csv(os.path.join(OUT_DIR, "crosstab_k2.csv"))

    print("\n=== Job level vs Cluster (k=3) ===")
    print(ct3)
    print("\n=== Job level vs Cluster (k=2) ===")
    print(ct2)
    print("\nSaved -> results/evaluation.csv, results/crosstab_k3.csv, results/crosstab_k2.csv")
