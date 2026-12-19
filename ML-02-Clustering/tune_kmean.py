# tune_kmean.py
# Step 5: ปรับพารามิเตอร์ K-Means
#
# Experiment 1 - Grid search
#   n_clusters : 2, 3, 4, 5, 6
#   init       : k-means++, random
#   n_init     : 1, 10, 20
#   max_iter   : 10, 100, 300
#   algorithm  : lloyd, elkan
#   scaler     : standard, minmax, robust   (วิธี scale feature ก่อนทำ K-Means)
#
# Experiment 2 - Stability test
#   รันค่าเดิมด้วย random seed 10 ค่า เพื่อดูว่า init และ n_init มีผลต่อความนิ่งของผลลัพธ์แค่ไหน
#
# เลือกค่าที่ดีที่สุดด้วย silhouette (ไม่ใช้เฉลย) เพราะ clustering เป็น unsupervised
# ส่วน ARI / NMI / purity ใช้ตรวจสอบเทียบกับ job level เท่านั้น
# รายละเอียดผลที่ได้:
#   - ตัวเลือกที่เลือกจาก silhouette จำกัดเฉพาะ n_init >= 10 เพราะ n_init = 1 ไม่เสถียร:
#     inertia เฉลี่ย 1,361 (std 87.6) และ ARI std 0.067 ขณะที่ n_init >= 10 ได้ inertia 1,294.64
#     และ ARI 0.558 เท่ากันทุก seed (std = 0)
#   - max_iter (10, 100, 300) และ algorithm (lloyd, elkan) ให้ผลเหมือนกันทุกค่า
#     แปลว่า K-Means ลู่เข้าภายในไม่เกิน 10 รอบ
#   - init (k-means++ / random) ให้ผลเท่ากันเมื่อ n_init >= 10
#   - Scaler: robust ให้ ARI ที่ k = 3 สูงสุด (0.632) แต่ silhouette ต่ำกว่า standard เล็กน้อย
#   - k = 4 ให้ purity 0.9975 และ ARI 0.579 สูงกว่า k = 3 แปลว่าทุกกลุ่มบริสุทธิ์ตามระดับงาน
#     โดย Mid ถูกแบ่งเป็น 2 กลุ่มย่อย (Mid ผลลัพธ์ปานกลาง / Mid ผลลัพธ์สูง)
#   - โมเดลที่ปรับแล้ว (standard, k-means++, n_init = 20) ได้ผลเท่ากับโมเดลตั้งต้น
# Input : results/edu_features.csv
# Output: results/tuning_result.csv
#         results/tuning_best_per_k.csv
#         results/tuning_top10_ari.csv
#         results/tuning_stability.csv
#         results/cluster_result_tuned.csv
#         results/crosstab_tuned.csv

import os
import time
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from evaluation import purity_score
from k_mean import load_features, reorder_cluster

OUT_DIR = "results"
RANDOM_STATE = 42
K_TUNE = 3          # k ที่ตรงกับ job level 3 ระดับ

K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def run_one(X, label, k, init, n_init, max_iter, algorithm, seed):
    start = time.time()
    model = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter,
                   algorithm=algorithm, random_state=seed)
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    return {
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "time_sec": used_time,
        "silhouette": silhouette_score(X, cluster),
        "ARI": adjusted_rand_score(label, cluster),
        "NMI": normalized_mutual_info_score(label, cluster),
        "purity": purity_score(label, cluster),
    }, cluster


if __name__ == "__main__":
    df, feature_cols = load_features()
    label = df["label"]

    # scale ข้อมูลครั้งเดียวต่อ scaler
    X_scaled = {}
    for s in SCALER_LIST:
        X_scaled[s] = get_scaler(s).fit_transform(df[feature_cols])

    # ---------- Experiment 1: grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    total = len(SCALER_LIST) * len(K_LIST) * len(INIT_LIST) * len(N_INIT_LIST) * len(MAX_ITER_LIST) * len(ALGORITHM_LIST)
    count = 0
    for scaler in SCALER_LIST:
        for k in K_LIST:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        for algorithm in ALGORITHM_LIST:
                            score, _ = run_one(X_scaled[scaler], label,
                                               k, init, n_init, max_iter, algorithm, RANDOM_STATE)
                            row = {"scaler": scaler, "k": k, "init": init, "n_init": n_init,
                                   "max_iter": max_iter, "algorithm": algorithm}
                            row.update(score)
                            rows.append(row)
                            count += 1
        print("scaler", scaler, "done (", count, "/", total, ")")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    # ค่าที่ดีที่สุดของแต่ละ (scaler, k) ตาม silhouette
    # silhouette เทียบกันได้เฉพาะภายใน scaler เดียวกัน
    # ถ้าคะแนนเท่ากัน เลือกค่าที่ปลอดภัยกว่า คือ n_init และ max_iter มากกว่า
    # เลือกจากค่าที่ n_init >= 10 เท่านั้น เพราะ n_init = 1 ผลขึ้นกับโชคของ seed (ดู Experiment 2)
    stable = tuning[tuning["n_init"] >= 10]
    sorted_tuning = stable.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"])
    best_per_k = best_per_k.sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    print("\nBest setting for each scaler and k (by silhouette):")
    show_cols = ["scaler", "k", "init", "n_init", "max_iter", "algorithm",
                 "silhouette", "ARI", "NMI", "purity"]
    print(best_per_k[show_cols].to_string(index=False))

    # เฉพาะอ้างอิง: ค่าไหนตรงกับ job level มากสุด (k=3) ไม่ใช้เลือกโมเดล
    top_ari = tuning[tuning["k"] == K_TUNE].sort_values("ARI", ascending=False).head(10)
    top_ari.to_csv(os.path.join(OUT_DIR, "tuning_top10_ari.csv"), index=False)
    print("\nTop 5 settings by ARI (k=3, reference only):")
    print(top_ari[show_cols].head(5).to_string(index=False))

    # ---------- Experiment 2: stability 10 seeds ----------
    print("\n=== Experiment 2: Stability (10 seeds, standard scaler, k=3) ===")
    rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(X_scaled["standard"], label,
                                   K_TUNE, init, n_init, 300, "lloyd", seed)
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                rows.append(row)
    stability = pd.DataFrame(rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"), inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
        ARI_mean=("ARI", "mean"), ARI_std=("ARI", "std"),
    ).round(4)
    print(summary)

    # ---------- Train the tuned model (k=3) ----------
    tuned = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == K_TUNE)].iloc[0]
    print("\nTuned model (standard, k=3): init =", tuned["init"], ", n_init =", tuned["n_init"],
          ", max_iter =", tuned["max_iter"], ", algorithm =", tuned["algorithm"])

    _, cluster = run_one(X_scaled["standard"], label, K_TUNE, tuned["init"],
                         int(tuned["n_init"]), int(tuned["max_iter"]), tuned["algorithm"], RANDOM_STATE)
    cluster = reorder_cluster(cluster, df["Starting_Salary"])

    # เก็บ pc1, pc2 จาก k_mean.py ไว้วาดกราฟ
    base = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    result = base[["Student_ID", "label", "pc1", "pc2"]].copy()
    result["cluster_tuned"] = cluster
    result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

    ct = pd.crosstab(result["label"], result["cluster_tuned"]).reindex(["Entry", "Mid", "Senior"])
    ct.to_csv(os.path.join(OUT_DIR, "crosstab_tuned.csv"))
    print(ct)

    print("\nSaved -> results/tuning_result.csv, tuning_best_per_k.csv, tuning_top10_ari.csv, tuning_stability.csv,")
    print("         cluster_result_tuned.csv, crosstab_tuned.csv")
