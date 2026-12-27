import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, f1_score

from load_data import CSV_DIR, PLOT_DIR, MODEL_DIR
from preprocess import load_train_test, FEATURES, CLASS_NAMES, RANDOM_STATE

BASE_MODEL_FILE = os.path.join(MODEL_DIR, "dt_base.pkl")


def train_decision_tree(X_train, y_train, params=None):
    model = DecisionTreeClassifier(random_state=RANDOM_STATE, **(params or {}))
    model.fit(X_train, y_train)
    return model


def evaluate(model, X, y):
    y_pred = model.predict(X)
    return accuracy_score(y, y_pred), f1_score(y, y_pred, average="macro")


def plot_feature_importance(model, file_name, title):
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(8, 5))
    plt.barh(imp.index, imp.values, color="teal")
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, file_name), dpi=120)
    plt.close()
    return imp.sort_values(ascending=False)


def plot_tree_top(model, file_name, title):
    plt.figure(figsize=(22, 10))
    plot_tree(model, feature_names=FEATURES, class_names=CLASS_NAMES,
              filled=True, rounded=True, max_depth=3, fontsize=9)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, file_name), dpi=120)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_train_test()
    model = train_decision_tree(X_train, y_train)

    train_acc, train_f1 = evaluate(model, X_train, y_train)
    test_acc, test_f1 = evaluate(model, X_test, y_test)

    result = pd.DataFrame([{"model": "baseline",
                            "depth": model.get_depth(),
                            "n_leaves": model.get_n_leaves(),
                            "train_accuracy": round(train_acc, 4),
                            "train_f1": round(train_f1, 4),
                            "test_accuracy": round(test_acc, 4),
                            "test_f1": round(test_f1, 4)}])
    print(result.to_string(index=False))
    result.to_csv(os.path.join(CSV_DIR, "04_baseline_result.csv"), index=False)

    imp = plot_feature_importance(model, "04_baseline_feature_importance.png",
                                  "Feature importance (baseline tree)")
    imp.to_csv(os.path.join(CSV_DIR, "04_baseline_feature_importance.csv"),
               header=["importance"])
    plot_tree_top(model, "04_baseline_tree.png", "Baseline Decision Tree (top 3 levels)")
    joblib.dump(model, BASE_MODEL_FILE)


if __name__ == "__main__":
    main()
