# preprocess.py
# Step 2: เตรียมข้อมูลก่อนทำ clustering
#   2.1 ตัดคอลัมน์ที่ไม่ใช้ (ตัวระบุ และคอลัมน์ที่มีค่าเดียวทั้งตาราง)
#   2.2 ตรวจ outlier ด้วยกฎ IQR (ตรวจอย่างเดียว ไม่ลบข้อมูล)
#   2.3 แยกคอลัมน์ออกเป็น 3 กลุ่ม
#       - feature   : คอลัมน์ตัวเลข ใช้ทำ K-Means
#       - label     : Current_Job_Level ใช้เทียบผลหลัง cluster เสร็จเท่านั้น
#       - profile   : Gender, Field_of_Study ใช้อธิบายแต่ละ cluster ภายหลัง
# รายละเอียดที่วิเคราะห์ได้:
#   - ใช้ 14 feature ตัวเลข (ตัด Student_ID และ Entrepreneurship ที่มีค่าเดียว)
#   - Current_Job_Level ไม่ถูกใช้เป็น feature เพื่อไม่ให้โมเดลเห็นเฉลย
#   - Age สัมพันธ์กับ feature อื่นต่ำ (|r| ประมาณ 0.13-0.24)
#     ส่วน 13 feature ที่เหลือสัมพันธ์กันสูงมาก: 66 จาก 78 คู่มี |r| > 0.9 (ต่ำสุด 0.79)
#     แปลว่าข้อมูลเกือบทั้งหมดอธิบายได้ด้วยแกนเดียว คือ "ระดับความสำเร็จ"
#     (GPA, SAT, ประสบการณ์ ทักษะ เงินเดือน ความพึงพอใจ ขึ้นลงไปด้วยกัน
#      ส่วน Years_to_Promotion และ Work_Life_Balance สัมพันธ์ในทิศตรงข้าม)
#   - Outlier ตามกฎ IQR: Certifications 60 แถว (15%), Internships_Completed 10 แถว (2.5%),
#     Work_Life_Balance 1 แถว ทุกค่าอยู่ในช่วงที่เป็นไปได้จริง (เช่น ใบรับรอง 0-5 ใบ) จึงเก็บไว้
#   - Starting_Salary เบ้ขวาเล็กน้อย (skew ประมาณ 0.46) และสเกลต่างจาก feature อื่นมาก
#     จึงต้อง standardize ก่อนทำ K-Means
# Input : results/edu_raw.csv
# Output: results/edu_features.csv
#         results/outlier_summary.csv
#         results/correlation.csv

import os
import pandas as pd

OUT_DIR = "results"
LABEL_COL = "Current_Job_Level"
ID_COL = "Student_ID"
PROFILE_COLS = ["Gender", "Field_of_Study"]


def find_constant_columns(df):
    # คอลัมน์ที่มีค่าเดียวทั้งตาราง ไม่มีข้อมูลช่วยแยกกลุ่ม
    return [c for c in df.columns if df[c].nunique() == 1]


def outlier_summary(df, cols):
    # นับ outlier ตามกฎ IQR: ต่ำกว่า Q1-1.5*IQR หรือสูงกว่า Q3+1.5*IQR
    rows = []
    for c in cols:
        q1 = df[c].quantile(0.25)
        q3 = df[c].quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        n_out = int(((df[c] < low) | (df[c] > high)).sum())
        rows.append([c, n_out, round(100 * n_out / len(df), 2)])
    return pd.DataFrame(rows, columns=["feature", "n_outlier", "percent"])


if __name__ == "__main__":
    raw = pd.read_csv(os.path.join(OUT_DIR, "edu_raw.csv"))
    print("Raw data:", raw.shape)

    constant_cols = find_constant_columns(raw)
    print("Constant columns (dropped):", constant_cols)

    # คอลัมน์ตัวเลขที่ใช้เป็น feature
    num_cols = raw.select_dtypes("number").columns.tolist()
    feature_cols = [c for c in num_cols if c not in constant_cols]
    print("Use", len(feature_cols), "features:", feature_cols)

    # outlier (ตรวจเท่านั้น)
    out = outlier_summary(raw, feature_cols)
    out.to_csv(os.path.join(OUT_DIR, "outlier_summary.csv"), index=False)
    print("\nOutlier (IQR rule):")
    print(out[out["n_outlier"] > 0].to_string(index=False))

    # correlation ระหว่าง feature
    corr = raw[feature_cols].corr().round(3)
    corr.to_csv(os.path.join(OUT_DIR, "correlation.csv"))

    # ตารางสุดท้าย: ตัวระบุ + label + profile + feature
    features = raw[[ID_COL, LABEL_COL] + PROFILE_COLS + feature_cols].copy()
    features = features.rename(columns={LABEL_COL: "label"})
    features.to_csv(os.path.join(OUT_DIR, "edu_features.csv"), index=False)
    print("\nFeature table:", features.shape)
    print("Saved -> results/edu_features.csv, outlier_summary.csv, correlation.csv")
