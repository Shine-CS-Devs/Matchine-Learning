"""รันทั้งขั้นตอน: โหลด -> เตรียม -> เลือก k -> จัดกลุ่ม -> ประเมิน -> tuning -> กราฟ"""
from pathlib import Path

import pandas as pd

from evaluation import external_metrics, internal_metrics, majority_baseline
from k_mean import pca_2d, run_kmeans, scan_k
from load_data import load_data
from plot_result import plot_cluster_profile, plot_k_selection, plot_pca, plot_tuning
from preprocess import FEATURES, LABELS, build_matrix
from tune_kmean import tune

RESULT_DIR = Path(__file__).parent / "results"
RESULT_DIR.mkdir(exist_ok=True)


def main():
    df = load_data()
    X = build_matrix(df, "StandardScaler")
    print(f"rows={len(df)}  features={len(FEATURES)}")

    # 1) เลือก k
    scan = scan_k(X)
    scan.to_csv(RESULT_DIR / "k_selection.csv", index=False)
    print(scan.round(4).to_string(index=False))
    plot_k_selection(scan)

    # 2) จัดกลุ่มและประเมินที่ k = 2 (เทียบ Target) และ k = 3 (เทียบสถานะ 3 แบบ)
    rows = []
    for k in [2, 3]:
        model, labels = run_kmeans(X, k)
        internal = internal_metrics(X, labels)
        for label_col in LABELS:
            ext = external_metrics(df[label_col], labels)
            rows.append(
                {
                    "k": k,
                    "label": label_col,
                    **internal,
                    **ext,
                    "Majority_baseline": majority_baseline(df[label_col]),
                }
            )
        df[f"cluster_k{k}"] = labels
        Z, var = pca_2d(X)
        plot_pca(Z, var, df["Target"], labels, k)
        if k == 3:
            plot_cluster_profile(df, labels, FEATURES)

    perf = pd.DataFrame(rows)
    perf.to_csv(RESULT_DIR / "clustering_performance.csv", index=False)
    print(perf.round(4).to_string(index=False))
    df[["Student_ID", "Timestamp", "Target", "cluster_k2", "cluster_k3"]].to_csv(
        RESULT_DIR / "cluster_assignments.csv", index=False
    )

    # 3) tuning
    tdf = tune(df, df["Target"])
    tdf.to_csv(RESULT_DIR / "tuning_results.csv", index=False)
    plot_tuning(tdf)
    print(tdf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
