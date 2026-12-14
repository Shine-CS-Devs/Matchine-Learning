"""ปรับพารามิเตอร์ K-Means แล้วดูว่าผลเปลี่ยนไหม"""
import itertools

import pandas as pd
from sklearn.metrics import silhouette_score

from evaluation import external_metrics
from k_mean import run_kmeans
from preprocess import build_matrix, build_matrix_with_categories


def tune(df, y_true):
    rows = []

    # 1) ชนิด scaler x จำนวนกลุ่ม k
    for scaler, k in itertools.product(
        ["StandardScaler", "MinMaxScaler", "RobustScaler", "None"], [2, 3, 4, 5]
    ):
        X = build_matrix(df, scaler)
        _, lab = run_kmeans(X, k)
        rows.append(
            {
                "experiment": "scaler_x_k",
                "scaler": scaler,
                "k": k,
                "init": "k-means++",
                "n_init": 10,
                "silhouette": silhouette_score(X, lab),
                **external_metrics(y_true, lab),
            }
        )

    # 2) init / n_init / algorithm (ใช้ StandardScaler, k=2 เทียบกับ Target)
    X = build_matrix(df, "StandardScaler")
    for init, n_init, algo in itertools.product(
        ["k-means++", "random"], [1, 10, 50], ["lloyd", "elkan"]
    ):
        _, lab = run_kmeans(X, 2, n_init=n_init, init=init, algorithm=algo)
        rows.append(
            {
                "experiment": f"init_{init}_ninit_{n_init}_{algo}",
                "scaler": "StandardScaler",
                "k": 2,
                "init": init,
                "n_init": n_init,
                "silhouette": silhouette_score(X, lab),
                **external_metrics(y_true, lab),
            }
        )

    # 3) เพิ่มฟีเจอร์เชิงกลุ่ม (one-hot)
    Xc = build_matrix_with_categories(df)
    for k in [2, 3]:
        _, lab = run_kmeans(Xc, k)
        rows.append(
            {
                "experiment": "with_categorical",
                "scaler": "StandardScaler",
                "k": k,
                "init": "k-means++",
                "n_init": 10,
                "silhouette": silhouette_score(Xc, lab),
                **external_metrics(y_true, lab),
            }
        )

    return pd.DataFrame(rows)
