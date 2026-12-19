# k_mean.py
# Step 3: K-Means clustering
#   3.1 Standardize feature (mean = 0, std = 1)
#   3.2 Elbow method + silhouette สำหรับ k = 2..10 เพื่อเลือก k
#   3.3 Train K-Means ที่ k = 3 (ตรงกับ Entry / Mid / Senior) และ k = 2 (เทียบ)
#   3.4 ลดมิติเป็น 2D ด้วย PCA (ใช้วาดกราฟเท่านั้น)
#   3.5 สรุปโปรไฟล์ของแต่ละ cluster (ค่าเฉลี่ย feature, สัดส่วน job level, สาขา)
# รายละเอียดที่วิเคราะห์ได้:
#   - PCA: PC1 อธิบาย 87.7%, PC2 อธิบาย 6.9% (รวม 94.6%) ตรงกับที่พบว่า feature ซ้อนทับกันมาก
#   - Elbow ไม่หักศอกชัดเจน inertia ลดแรงสุดที่ k = 2 -> 3 (2,200 -> 1,295) แล้วลดช้าลง
#     Silhouette สูงสุดที่ k = 2 (0.487) แต่ k = 2 รวมระดับงานเข้าด้วยกัน
#     จึงเลือก k = 3 (silhouette 0.459) ให้ตรงกับ Entry / Mid / Senior
#   - ผล k = 3 (เรียงตามเงินเดือนเฉลี่ย):
#       cluster 0 (80 คน)  = Entry ทั้งหมด  เงินเดือนเฉลี่ย 48,725  ใช้เวลาเลื่อนตำแหน่ง 4.96 ปี
#       cluster 1 (191 คน) = Mid ทั้งหมด    เงินเดือนเฉลี่ย 80,293
#       cluster 2 (129 คน) = Senior 59 + Mid 70  เงินเดือนเฉลี่ย 122,411  ใช้เวลาเลื่อนตำแหน่ง 1.54 ปี
#   - Mid 70 คนใน cluster 2 มีผลลัพธ์สูงกว่า Mid ที่เหลือ:
#     เงินเดือน 106,386 (เทียบ 80,293), GPA 3.68 (เทียบ 3.40), ใบรับรอง 3.24 (เทียบ 2.44)
#     และกระจุกในสาขา Medicine (14) กับ Computer Science (12)
#     K-Means จึงจัดกลุ่มตามระดับผลลัพธ์ มากกว่าตำแหน่งงานตามชื่อ
#   - สาขา: Arts ทั้ง 32 คนอยู่ cluster 0, Law/Engineering/Business เป็นหลักของ cluster 1,
#     Computer Science (45) และ Medicine (31) เป็นหลักของ cluster 2
#   - สัดส่วนผู้หญิง: cluster 0 = 21.2%, cluster 1 = 52.9%, cluster 2 = 63.6%
#     (ภาพรวม Male/Female เท่ากัน แต่ระดับ Entry เป็นผู้ชายมากกว่า เป็นข้อสังเกตเชิงพรรณนา)
# Input : results/edu_features.csv
# Output: results/elbow_result.csv
#         results/cluster_result.csv
#         results/cluster_centers.csv
#         results/cluster_profile.csv
#         results/pca_variance.csv

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = "results"
K_MAIN = 3
RANDOM_STATE = 42
META_COLS = ["Student_ID", "label", "Gender", "Field_of_Study"]


def load_features():
    df = pd.read_csv(os.path.join(OUT_DIR, "edu_features.csv"))
    feature_cols = [c for c in df.columns if c not in META_COLS]
    return df, feature_cols


def reorder_cluster(cluster, salary):
    # เลขกลุ่มของ K-Means สุ่มลำดับ จึงเรียงใหม่ให้ cluster 0 = เงินเดือนเฉลี่ยต่ำสุด
    mean_salary = pd.Series(np.asarray(salary)).groupby(np.asarray(cluster)).mean().sort_values()
    mapping = {old: new for new, old in enumerate(mean_salary.index)}
    return np.array([mapping[c] for c in cluster])


def run_elbow(X, k_min=2, k_max=10):
    result = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        result.append([k, model.inertia_, sil])
        print("k =", k, " inertia =", round(model.inertia_, 2), " silhouette =", round(sil, 4))
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])


if __name__ == "__main__":
    df, feature_cols = load_features()
    print("Use", len(feature_cols), "features:", feature_cols)

    # standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    # elbow method
    print("\n--- Elbow method ---")
    elbow = run_elbow(X)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    # K-Means k = 3
    print("\n--- Train K-Means k =", K_MAIN, "---")
    km3 = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    cluster_k3 = reorder_cluster(km3.fit_predict(X), df["Starting_Salary"])

    # K-Means k = 2
    print("--- Train K-Means k = 2 ---")
    km2 = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    cluster_k2 = reorder_cluster(km2.fit_predict(X), df["Starting_Salary"])

    # PCA 2D สำหรับวาดกราฟ
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance:", pca.explained_variance_ratio_.round(3))
    pd.DataFrame({"component": ["PC1", "PC2"],
                  "explained_variance": pca.explained_variance_ratio_}).to_csv(
        os.path.join(OUT_DIR, "pca_variance.csv"), index=False)

    # บันทึกผล cluster
    result = df[["Student_ID", "label", "Gender", "Field_of_Study"]].copy()
    result["cluster_k3"] = cluster_k3
    result["cluster_k2"] = cluster_k2
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    # ค่ากลางของแต่ละ cluster (หน่วยเดิมของข้อมูล)
    centers = df[feature_cols].groupby(cluster_k3).mean().round(3)
    centers.insert(0, "size", pd.Series(cluster_k3).value_counts().sort_index().values)
    centers.index.name = "cluster"
    centers.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"))

    # โปรไฟล์ cluster: สัดส่วน job level และสาขาที่พบมากสุด
    profile = []
    for c in range(K_MAIN):
        sub = result[result["cluster_k3"] == c]
        level_pct = sub["label"].value_counts(normalize=True).round(3)
        top_field = sub["Field_of_Study"].value_counts().head(3)
        profile.append({
            "cluster": c,
            "size": len(sub),
            "pct_Entry": level_pct.get("Entry", 0),
            "pct_Mid": level_pct.get("Mid", 0),
            "pct_Senior": level_pct.get("Senior", 0),
            "pct_Female": round((sub["Gender"] == "Female").mean(), 3),
            "top3_fields": ", ".join(k + "(" + str(v) + ")" for k, v in top_field.items()),
        })
    profile = pd.DataFrame(profile)
    profile.to_csv(os.path.join(OUT_DIR, "cluster_profile.csv"), index=False)

    print("\nCluster size (k=3):")
    print(result["cluster_k3"].value_counts().sort_index())
    print("\nCluster centers (k=3):")
    print(centers.T.to_string())
    print("\nCluster profile (k=3):")
    print(profile.to_string(index=False))
    print("Saved -> results/elbow_result.csv, cluster_result.csv, cluster_centers.csv, cluster_profile.csv")
