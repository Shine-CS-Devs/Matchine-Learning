# load_data.py
# Step 1: โหลดข้อมูลนักศึกษาและตรวจคุณภาพข้อมูลเบื้องต้น
# Dataset: education_career_success.csv (1 แถว = นักศึกษา 1 คน)
# รายละเอียดข้อมูลที่ตรวจพบ:
#   - 400 แถว 19 คอลัมน์ ไม่มีค่าว่าง ไม่มีแถวซ้ำ และ Student_ID ไม่ซ้ำ
#   - Entrepreneurship มีค่าเดียวคือ "No" ทั้ง 400 แถว จึงไม่ช่วยแยกกลุ่ม
#   - Gender สมดุล: Male 200 / Female 200
#   - Current_Job_Level ไม่สมดุล: Mid 261, Entry 80, Senior 59
#   - Field_of_Study มี 11 สาขา แต่ Finance (5), Education (3), Nursing (3) น้อยมาก
# Input : data/education_career_success.csv
# Output: results/edu_raw.csv
#         results/data_quality.csv

import os
import pandas as pd

DATA_FILE = os.path.join("data", "education_career_success.csv")
OUT_DIR = "results"


def load_all_data():
    # อ่านไฟล์ csv ทั้งหมด
    return pd.read_csv(DATA_FILE)


def check_quality(df):
    # สรุปแต่ละคอลัมน์: ชนิดข้อมูล, ค่าว่าง, จำนวนค่าที่ไม่ซ้ำ, min / max
    rows = []
    for col in df.columns:
        is_num = pd.api.types.is_numeric_dtype(df[col])
        rows.append([
            col,
            str(df[col].dtype),
            int(df[col].isna().sum()),
            int(df[col].nunique()),
            df[col].min() if is_num else "-",
            df[col].max() if is_num else "-",
        ])
    return pd.DataFrame(rows, columns=["column", "dtype", "missing", "n_unique", "min", "max"])


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_all_data()
    print("Data shape:", df.shape)
    print("Duplicate rows:", df.duplicated().sum())
    print("Duplicate Student_ID:", df["Student_ID"].duplicated().sum())

    quality = check_quality(df)
    print(quality.to_string(index=False))

    print("\nJob level:")
    print(df["Current_Job_Level"].value_counts())

    df.to_csv(os.path.join(OUT_DIR, "edu_raw.csv"), index=False)
    quality.to_csv(os.path.join(OUT_DIR, "data_quality.csv"), index=False)
    print("Saved -> results/edu_raw.csv, results/data_quality.csv")
