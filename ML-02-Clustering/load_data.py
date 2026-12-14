"""โหลดข้อมูล Mental Health Wearable และแตกคอลัมน์ที่เก็บเป็นข้อความให้เป็นตัวเลข"""
import ast
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "mental_health_wearable_data.csv"

EEG_COLS = ["EEG_1", "EEG_2", "EEG_3", "EEG_4"]
PF_COLS = ["PF_1", "PF_2"]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)

    # EEG_Frequency_Bands เก็บเป็นข้อความ "[a, b, c, d]" -> 4 คอลัมน์
    eeg = df["EEG_Frequency_Bands"].apply(ast.literal_eval).apply(pd.Series)
    eeg.columns = EEG_COLS

    # Preprocessed_Features เก็บเป็นข้อความ "(x, y)" -> 2 คอลัมน์
    pf = df["Preprocessed_Features"].apply(ast.literal_eval).apply(pd.Series)
    pf.columns = PF_COLS

    df = pd.concat([df, eeg, pf], axis=1)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df


if __name__ == "__main__":
    d = load_data()
    print(d.shape)
    print(d.isna().sum().sum(), "missing values")
    print(d[EEG_COLS + PF_COLS + ["GSR_Values"]].describe().T)
