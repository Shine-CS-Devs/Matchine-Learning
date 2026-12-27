import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

import decision_tree
import fine_tune
from load_data import CSV_DIR, PLOT_DIR
from preprocess import load_train_test, CLASS_NAMES


def load_model(path, script):
    if not os.path.exists(path):
        script.main()
    return joblib.load(path)


def score_model(y_test, y_pred, name):
    return {"model": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="macro"),
            "f1": f1_score(y_test, y_pred, average="macro")}


def test_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES,
                                   output_dict=True)
    pd.DataFrame(report).T.round(4).to_csv(
        os.path.join(CSV_DIR, "06_report_%s.csv" % name))

    pd.DataFrame({"actual": y_test, "predict": y_pred}, index=y_test.index).to_csv(
        os.path.join(CSV_DIR, "06_prediction_%s.csv" % name))

    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(cmap="Blues",
                                                                values_format="d")
    plt.title("Confusion matrix - %s" % name)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "06_confusion_matrix_%s.png" % name), dpi=120)
    plt.close()

    result = score_model(y_test, y_pred, name)
    result["depth"] = model.get_depth()
    result["n_leaves"] = model.get_n_leaves()
    return result


def plot_compare(compare):
    metrics = ["accuracy", "precision", "recall", "f1"]
    ax = compare.set_index("model")[metrics].T.plot(
        kind="bar", figsize=(9, 5), color=["lightgray", "gray", "seagreen"])
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    plt.title("Guessing vs Baseline vs Tuned (test set)")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "06_compare_models.png"), dpi=120)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    X_train, X_test, y_train, y_test = load_train_test()

    base_model = load_model(decision_tree.BASE_MODEL_FILE, decision_tree)
    best_model = load_model(fine_tune.BEST_MODEL_FILE, fine_tune)

    guess = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    results = [score_model(y_test, guess.predict(X_test), "guess"),
               test_model(base_model, X_test, y_test, "baseline"),
               test_model(best_model, X_test, y_test, "tuned")]

    compare = pd.DataFrame(results).round(4)
    compare[["depth", "n_leaves"]] = compare[["depth", "n_leaves"]].astype("Int64")
    compare.to_csv(os.path.join(CSV_DIR, "06_compare_models.csv"), index=False)
    plot_compare(compare)
    print(compare.to_string(index=False))


if __name__ == "__main__":
    main()
