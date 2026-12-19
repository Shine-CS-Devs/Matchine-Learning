# plot_result.py
# Step 6: อ่านไฟล์ผลลัพธ์ .csv แล้ววาดกราฟ
# Input : results/*.csv
# Output: figures/*.png
# รายละเอียดกราฟ:
#   1  correlation heatmap: feature ส่วนใหญ่สัมพันธ์กันสูงมาก ยกเว้น Age
#   2  boxplot ตาม job level: เงินเดือน, GPA, Job_Offers, ความพึงพอใจ เพิ่มตามระดับ
#      ส่วน Years_to_Promotion และ Work_Life_Balance ลดลง
#   3  elbow + silhouette  4-5  PCA เทียบเฉลยกับ K-Means  6-7  crosstab
#   8  ตารางเทียบ metric  9  โปรไฟล์ cluster  10  สาขาเทียบ cluster
#   11-13  ผล tuning  14  crosstab ของโมเดลที่ปรับแล้ว

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "results"
FIG_DIR = "figures"

LEVELS = ["Entry", "Mid", "Senior"]
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
LEVEL_COLOR = {"Entry": "tab:blue", "Mid": "tab:orange", "Senior": "tab:green"}


def plot_correlation():
    # heatmap ความสัมพันธ์ระหว่าง feature
    corr = pd.read_csv(os.path.join(OUT_DIR, "correlation.csv"), index_col=0)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index, fontsize=8)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.6 else "black")
    plt.colorbar(im)
    ax.set_title("Correlation between features")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_correlation.png"), dpi=150)
    plt.close()


def plot_feature_boxplot():
    feat = pd.read_csv(os.path.join(OUT_DIR, "edu_features.csv"))
    show = ["Starting_Salary", "University_GPA", "Job_Offers",
            "Career_Satisfaction", "Years_to_Promotion", "Work_Life_Balance"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(show):
        data = [feat[feat["label"] == lev][col] for lev in LEVELS]
        bp = axes[i].boxplot(data, tick_labels=LEVELS, patch_artist=True)
        for patch, lev in zip(bp["boxes"], LEVELS):
            patch.set_facecolor(LEVEL_COLOR[lev])
            patch.set_alpha(0.5)
        axes[i].set_title(col)
        axes[i].set_xlabel("Current job level")
    plt.suptitle("Feature distribution by job level")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_feature_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    elbow = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method and Silhouette score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_elbow.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    var = pd.read_csv(os.path.join(OUT_DIR, "pca_variance.csv"))["explained_variance"]
    xlab = "PC1 (" + str(round(var[0] * 100, 1)) + "%)"
    ylab = "PC2 (" + str(round(var[1] * 100, 1)) + "%)"

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # ซ้าย: job level จริง
    for lev in LEVELS:
        sub = res[res["label"] == lev]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=15, color=LEVEL_COLOR[lev], label=lev)
    axes[0].set_title("True label (Current job level)")
    axes[0].set_xlabel(xlab)
    axes[0].set_ylabel(ylab)
    axes[0].legend(fontsize=8)

    # ขวา: cluster ของ K-Means
    for c in sorted(res["cluster_k3"].unique()):
        sub = res[res["cluster_k3"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=15, color=COLORS[c], label="Cluster " + str(c))
    axes[1].set_title("K-Means result (k=3)")
    axes[1].set_xlabel(xlab)
    axes[1].set_ylabel(ylab)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "4_cluster_pca_k3.png"), dpi=150)
    plt.close()

    # k = 2
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in sorted(res["cluster_k2"].unique()):
        sub = res[res["cluster_k2"] == c]
        ax.scatter(sub["pc1"], sub["pc2"], s=15, color=COLORS[c], label="Cluster " + str(c))
    mid = res[res["label"] == "Mid"]
    ax.scatter(mid["pc1"], mid["pc2"], s=40, facecolors="none",
               edgecolors="black", linewidths=0.6, label="True Mid level")
    ax.set_title("K-Means result (k=2)")
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "5_cluster_pca_k2.png"), dpi=150)
    plt.close()


def plot_crosstab(file_name, title, out_name):
    ct = pd.read_csv(os.path.join(OUT_DIR, file_name), index_col=0)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(["Cluster " + str(c) for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            color = "white" if v > ct.values.max() / 2 else "black"
            ax.text(j, i, str(v), ha="center", va="center", color=color)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("True job level")
    ax.set_title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def plot_evaluation():
    ev = pd.read_csv(os.path.join(OUT_DIR, "evaluation.csv"))
    metrics = ["silhouette", "ARI", "NMI", "purity"]

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = range(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].values.astype(float)
        pos = [p + i * width for p in x]
        bars = ax.bar(pos, values, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, str(round(v, 2)), ha="center", fontsize=8)
    ax.set_xticks([p + width / 2 for p in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Clustering evaluation")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_evaluation.png"), dpi=150)
    plt.close()


def plot_cluster_profile():
    # ค่าเฉลี่ย feature หลักของแต่ละ cluster (scale เป็น 0-1 เพื่อเทียบกัน)
    centers = pd.read_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index_col=0)
    show = ["University_GPA", "Projects_Completed", "Certifications", "Job_Offers",
            "Starting_Salary", "Career_Satisfaction", "Years_to_Promotion", "Work_Life_Balance"]
    data = centers[show]
    scaled = (data - data.min()) / (data.max() - data.min())

    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.25
    x = np.arange(len(show))
    for i, c in enumerate(scaled.index):
        ax.bar(x + i * width, scaled.loc[c].values, width, color=COLORS[i],
               label="Cluster " + str(c) + " (n=" + str(int(centers.loc[c, "size"])) + ")")
    ax.set_xticks(x + width)
    ax.set_xticklabels(show, rotation=30, ha="right")
    ax.set_ylabel("Mean (scaled 0-1)")
    ax.set_title("Cluster profile (k=3)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "9_cluster_profile.png"), dpi=150)
    plt.close()


def plot_field_by_cluster():
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    ct = pd.crosstab(res["Field_of_Study"], res["cluster_k3"])
    # เรียงสาขาตามเงินเดือนเฉลี่ย
    feat = pd.read_csv(os.path.join(OUT_DIR, "edu_features.csv"))
    order = feat.groupby("Field_of_Study")["Starting_Salary"].mean().sort_values().index
    ct = ct.reindex(order)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(ct.values, cmap="Blues")
    ax.set_xticks(range(ct.shape[1]))
    ax.set_xticklabels(["Cluster " + str(c) for c in ct.columns])
    ax.set_yticks(range(ct.shape[0]))
    ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > ct.values.max() / 2 else "black")
    ax.set_title("Field of study vs Cluster (k=3)\n(sorted by mean starting salary, low to high)")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "10_field_by_cluster.png"), dpi=150)
    plt.close()


def plot_tuning_scaler_k():
    best = pd.read_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"))
    metrics = ["silhouette", "ARI", "purity"]
    titles = ["Silhouette (no label)", "ARI vs job level", "Purity vs job level"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for i, m in enumerate(metrics):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler]
            axes[i].plot(sub["k"], sub[m], "o-", color=COLORS[j], label=scaler)
        axes[i].set_title(titles[i])
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend()
    plt.suptitle("Tuning: effect of scaler and k (best setting of each)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "11_tuning_scaler_k.png"), dpi=150)
    plt.close()


def set_zoom_ylim(ax, values):
    # ซูมแกน y ให้เห็นความต่าง ถ้าค่าเท่ากันทุกแท่งให้ใช้แกนเริ่มที่ 0
    lo, hi = min(values), max(values)
    if hi - lo < 1e-6 * abs(hi):
        ax.set_ylim(0, hi * 1.25)
    else:
        ax.set_ylim(lo - (hi - lo) * 0.3, hi + (hi - lo) * 0.1)


def plot_tuning_params():
    t = pd.read_csv(os.path.join(OUT_DIR, "tuning_result.csv"))
    t = t[(t["scaler"] == "standard") & (t["k"] == 3)]
    params = ["init", "n_init", "max_iter", "algorithm"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        set_zoom_ylim(axes[0, i], mean_score["inertia"].values)
        axes[0, i].set_title(p + " -> inertia (lower better)")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        set_zoom_ylim(axes[1, i], mean_score["silhouette"].values)
        axes[1, i].set_title(p + " -> silhouette (higher better)")
    plt.suptitle("Tuning: average effect of each parameter (standard scaler, k=3)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "12_tuning_params.png"), dpi=150)
    plt.close()


def plot_tuning_stability():
    st = pd.read_csv(os.path.join(OUT_DIR, "tuning_stability.csv"))
    groups = []
    names = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            groups.append(st[(st["init"] == init) & (st["n_init"] == n_init)])
            names.append(init + "\nn_init=" + str(n_init))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].boxplot([g["inertia"] for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 random seeds (lower better)")
    axes[1].boxplot([g["ARI"] for g in groups], tick_labels=names)
    axes[1].set_title("ARI vs job level over 10 random seeds")
    plt.suptitle("Tuning: stability of init and n_init (standard scaler, k=3)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "13_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_correlation()
    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_crosstab("crosstab_k3.csv", "True job level vs Cluster (k=3)", "6_crosstab_k3.png")
    plot_crosstab("crosstab_k2.csv", "True job level vs Cluster (k=2)", "7_crosstab_k2.png")
    plot_evaluation()
    plot_cluster_profile()
    plot_field_by_cluster()

    # กราฟจาก tune_kmean.py (เฉพาะเมื่อรัน tune แล้ว)
    if os.path.exists(os.path.join(OUT_DIR, "tuning_result.csv")):
        plot_tuning_scaler_k()
        plot_tuning_params()
        plot_tuning_stability()
        plot_crosstab("crosstab_tuned.csv", "True job level vs Cluster (tuned k=3)", "14_crosstab_tuned.png")

    print("Saved all figures in folder:", FIG_DIR)
