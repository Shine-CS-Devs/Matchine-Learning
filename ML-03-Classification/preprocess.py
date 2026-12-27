import os
import pandas as pd
from sklearn.model_selection import train_test_split

from load_data import load_data, CSV_DIR

TEST_SIZE = 0.2
RANDOM_STATE = 42
CLASS_NAMES = ["Low", "Medium", "High"]
TIME_CODE = {"morning": 0, "afternoon": 1, "evening": 2}
GENDER_CODE = {"F": 0, "M": 1}
FEATURES = ["age", "gender", "time_of_day",
            "eeg_mean", "eeg_std", "eeg_max", "eeg_min"]
TARGET = "stress"

TRAIN_FILE = os.path.join(CSV_DIR, "train_data.csv")
TEST_FILE = os.path.join(CSV_DIR, "test_data.csv")


def clean_data(df):
    return df.dropna().drop_duplicates()


def encode_data(df):
    df = df.copy()
    df["gender"] = df["gender"].map(GENDER_CODE)
    df["time_of_day"] = df["time_of_day"].map(TIME_CODE)
    return df


def split_data(df):
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE, stratify=y)


def load_train_test():
    if not (os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE)):
        main()
    train = pd.read_csv(TRAIN_FILE, index_col=0)
    test = pd.read_csv(TEST_FILE, index_col=0)
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    df = encode_data(clean_data(load_data()))
    X_train, X_test, y_train, y_test = split_data(df)

    pd.concat([X_train, y_train], axis=1).to_csv(TRAIN_FILE)
    pd.concat([X_test, y_test], axis=1).to_csv(TEST_FILE)

    count = pd.DataFrame({"train": y_train.value_counts().sort_index(),
                          "test": y_test.value_counts().sort_index()})
    count.index = CLASS_NAMES
    count.to_csv(os.path.join(CSV_DIR, "03_class_count.csv"))

    print("Train size :", X_train.shape)
    print("Test size  :", X_test.shape)
    print(count)


if __name__ == "__main__":
    main()
