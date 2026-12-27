import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import load_data, PLOT_DIR
from preprocess import clean_data, encode_data, CLASS_NAMES, TARGET

EEG_COLS = ["eeg_mean", "eeg_std", "eeg_max", "eeg_min"]


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, name), dpi=120)
    plt.close()


def plot_histogram(df):
    df[["age"] + EEG_COLS].hist(bins=30, figsize=(14, 8),
                                color="steelblue", edgecolor="black")
    plt.suptitle("Histogram of numeric columns")
    save_fig("02_histogram.png")


def plot_correlation(df):
    cols = ["age", "gender", "time_of_day"] + EEG_COLS + ["valence", "arousal", "stress"]
    plt.figure(figsize=(10, 8))
    sns.heatmap(encode_data(df)[cols].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation heatmap")
    save_fig("02_correlation.png")


def plot_class_distribution(df):
    count = df[TARGET].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    bars = plt.bar(CLASS_NAMES, count.values, color=["green", "gold", "red"])
    plt.bar_label(bars)
    plt.title("Stress class distribution")
    plt.ylabel("Count")
    save_fig("02_class_distribution.png")


def plot_boxplot_by_class(df):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flatten(), EEG_COLS + ["age"]):
        sns.boxplot(x=TARGET, y=col, data=df, ax=ax)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_title(col)
    axes[1, 2].axis("off")
    plt.suptitle("Features by stress level")
    save_fig("02_boxplot_by_class.png")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    df = clean_data(load_data())
    plot_histogram(df)
    plot_correlation(df)
    plot_class_distribution(df)
    plot_boxplot_by_class(df)
    print("Saved plots to result_plot/")


if __name__ == "__main__":
    main()
