"""เลือกฟีเจอร์และปรับสเกลก่อนทำ clustering"""
import numpy as np
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from load_data import EEG_COLS, PF_COLS

# ฟีเจอร์ตัวเลขที่ใช้จัดกลุ่ม (ไม่ใช้ Target และป้ายสถานะ เพราะเป็น unsupervised)
FEATURES = EEG_COLS + ["GSR_Values", "Duration (minutes)", "Age"] + PF_COLS

# ป้ายจริงที่ใช้ "ตรวจผล" หลังจัดกลุ่มเท่านั้น ไม่ได้ใช้ตอนฝึก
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
    """ทดลองเพิ่มฟีเจอร์เชิงกลุ่ม (one-hot) ใช้ในส่วน tuning"""
    import pandas as pd

    cat = pd.get_dummies(
        df[["Gender", "Session_Type", "Environmental_Context"]], dtype=float
    )
    base = df[FEATURES].astype(float)
    X = pd.concat([base, cat], axis=1).to_numpy()
    cls = SCALERS[scaler]
    return cls().fit_transform(X) if cls is not None else np.asarray(X)
