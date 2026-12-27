import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from load_data import CSV_DIR, PLOT_DIR, MODEL_DIR
from preprocess import load_train_test, RANDOM_STATE
from decision_tree import train_decision_tree, plot_feature_importance, plot_tree_top

BEST_MODEL_FILE = os.path.join(MODEL_DIR, "dt_best.pkl")

PARAM_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 3, 4, 6, 8, 10, 15, None],
    "min_samples_split": [2, 10, 20, 50],
    "min_samples_leaf": [1, 5, 10, 20],
}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def grid_search(X_train, y_train):
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
    grid = GridSearchCV(dt, PARAM_GRID, cv=CV, scoring="accuracy",
                        n_jobs=-1, return_train_score=True)
    grid.fit(X_train, y_train)
    return grid


def depth_curve(X_train, y_train, best_params):
    rows = []
    for depth in range(1, 26):
        params = dict(best_params, max_depth=depth)
        dt = DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
        cv = cross_validate(dt, X_train, y_train, cv=CV,
                            scoring="accuracy", return_train_score=True)
        rows.append({"max_depth": depth,
                     "train_accuracy": cv["train_score"].mean(),
                     "val_accuracy": cv["test_score"].mean()})
    return pd.DataFrame(rows)


def plot_depth_curve(curve):
    plt.figure(figsize=(9, 5))
    plt.plot(curve["max_depth"], curve["train_accuracy"], marker="o", label="Train")
    plt.plot(curve["max_depth"], curve["val_accuracy"], marker="o",
             label="Validation (5-fold)")
    plt.title("Accuracy vs max_depth")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_depth_curve.png"), dpi=120)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_train_test()
    grid = grid_search(X_train, y_train)

    print("Best parameters  :", grid.best_params_)
    print("Best CV accuracy : %.4f" % grid.best_score_)

    keep = ["params", "mean_train_score", "mean_test_score",
            "std_test_score", "rank_test_score"]
    pd.DataFrame(grid.cv_results_)[keep].sort_values("rank_test_score").to_csv(
        os.path.join(CSV_DIR, "05_grid_search_result.csv"), index=False)

    best = dict(grid.best_params_, best_cv_accuracy=round(grid.best_score_, 4))
    pd.DataFrame([best]).to_csv(os.path.join(CSV_DIR, "05_best_params.csv"), index=False)

    curve = depth_curve(X_train, y_train, grid.best_params_)
    curve.round(4).to_csv(os.path.join(CSV_DIR, "05_depth_curve.csv"), index=False)
    plot_depth_curve(curve)

    model = train_decision_tree(X_train, y_train, grid.best_params_)
    imp = plot_feature_importance(model, "05_best_feature_importance.png",
                                  "Feature importance (tuned tree)")
    imp.to_csv(os.path.join(CSV_DIR, "05_best_feature_importance.csv"),
               header=["importance"])
    plot_tree_top(model, "05_best_tree.png", "Tuned Decision Tree (top 3 levels)")
    joblib.dump(model, BEST_MODEL_FILE)


if __name__ == "__main__":
    main()
