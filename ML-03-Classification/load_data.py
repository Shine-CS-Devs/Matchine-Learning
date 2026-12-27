import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_")
CSV_DIR = os.path.join(BASE_DIR, "result_csv")
PLOT_DIR = os.path.join(BASE_DIR, "result_plot")
MODEL_DIR = os.path.join(BASE_DIR, "model")
DATA_FILE = os.path.join(DATA_DIR, "eeg_dataset.csv")


def load_data():
    return pd.read_csv(DATA_FILE)


def data_summary(df):
    summary = pd.DataFrame()
    summary["dtype"] = df.dtypes.astype(str)
    summary["count"] = df.count()
    summary["missing"] = df.isna().sum()
    summary["unique"] = df.nunique()
    numbers = df.select_dtypes("number")
    summary["mean"] = numbers.mean().round(4)
    summary["std"] = numbers.std().round(4)
    summary["min"] = numbers.min()
    summary["max"] = numbers.max()
    return summary


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    df = load_data()
    summary = data_summary(df)

    print("Data shape :", df.shape)
    print(df.head())
    print(summary)

    df.head(20).to_csv(os.path.join(CSV_DIR, "01_data_head.csv"), index=False)
    summary.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"))


if __name__ == "__main__":
    main()
