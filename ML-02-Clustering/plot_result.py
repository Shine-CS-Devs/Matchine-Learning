"""สร้างกราฟผล clustering"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)


def plot_k_selection(scan):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(scan["k"], scan["inertia"], marker="o")
    ax[0].set(title="Elbow method", xlabel="k", ylabel="Inertia")
    ax[1].plot(scan["k"], scan["silhouette"], marker="o", color="tab:orange")
    ax[1].set(title="Silhouette score", xlabel="k", ylabel="Silhouette")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "k_selection.png", dpi=150)
    plt.close(fig)


def plot_pca(Z, var, y_true, labels, k):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, c, title in [
        (ax[0], y_true, "True label (Target)"),
        (ax[1], labels, f"K-Means clusters (k={k})"),
    ]:
        sc = a.scatter(Z[:, 0], Z[:, 1], c=c, cmap="tab10", s=14, alpha=0.8)
        a.set(
            title=title,
            xlabel=f"PC1 ({var[0]*100:.1f}%)",
            ylabel=f"PC2 ({var[1]*100:.1f}%)",
        )
        a.grid(alpha=0.3)
    fig.suptitle(f"PCA 2D — variance explained {sum(var)*100:.1f}%")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"pca_k{k}.png", dpi=150)
    plt.close(fig)


def plot_tuning(tune_df):
    sub = tune_df[tune_df["experiment"] == "scaler_x_k"]
    pivot = sub.pivot(index="k", columns="scaler", values="silhouette")
    ax = pivot.plot(marker="o", figsize=(7, 4.5))
    ax.set(title="Effect of scaler and k on silhouette", xlabel="k", ylabel="Silhouette")
    ax.grid(alpha=0.3)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "tuning_scaler_k.png", dpi=150)
    plt.close(fig)


def plot_cluster_profile(df, labels, features):
    """ค่าเฉลี่ยของแต่ละฟีเจอร์ในแต่ละกลุ่ม (z-score) เพื่อดูว่ากลุ่มต่างกันตรงไหน"""
    import pandas as pd

    z = (df[features] - df[features].mean()) / df[features].std()
    prof = z.groupby(labels).mean()
    fig, ax = plt.subplots(figsize=(9, 3 + 0.6 * len(prof)))
    im = ax.imshow(prof.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(features)), features, rotation=40, ha="right")
    ax.set_yticks(range(len(prof)), [f"Cluster {i}" for i in prof.index])
    for i in range(prof.shape[0]):
        for j in range(prof.shape[1]):
            ax.text(j, i, f"{prof.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="mean z-score")
    ax.set_title("Cluster profile")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cluster_profile.png", dpi=150)
    plt.close(fig)
