import numpy as np
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from load_data import EEG_COLS, PF_COLS


FEATURES = EEG_COLS + ["GSR_Values", "Duration (minutes)", "Age"] + PF_COLS


LABELS = ["Target", "Emotional_State", "Cognitive_State"]

SCALERS = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler": MinMaxScaler,
    "RobustScaler": RobustScaler,
    "None": None,
}


def build_matrix(df, scaler="StandardScaler", features=FEATURES):
    X = df[features].to_numpy(dtype=float)
    cls = SCALERS[scaler]
    if cls is not None:
        X = cls().fit_transform(X)
    return X


def build_matrix_with_categories(df, scaler="StandardScaler"):
    import pandas as pd

    cat = pd.get_dummies(
        df[["Gender", "Session_Type", "Environmental_Context"]], dtype=float
    )
    base = df[FEATURES].astype(float)
    X = pd.concat([base, cat], axis=1).to_numpy()
    cls = SCALERS[scaler]
    return cls().fit_transform(X) if cls is not None else np.asarray(X)
