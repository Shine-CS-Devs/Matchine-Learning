# EEG-Stress-Classification

โปรเจกต์ Python ที่ใช้ Decision Tree จำแนกระดับความเครียดจากข้อมูลการบันทึก EEG เป็น 3 ระดับ ได้แก่ Low (ต่ำ), Medium (ปานกลาง) และ High (สูง) ประกอบด้วยการโหลดข้อมูล การแสดงภาพข้อมูล การเตรียมข้อมูล การฝึกโมเดล การปรับพารามิเตอร์ และการทดสอบ ผลลัพธ์บันทึกเป็นไฟล์ .csv และแสดงด้วยกราฟ

### ข้อมูลและการตั้งค่าการทดลอง

| รายการ | รายละเอียด |
| --- | --- |
| Dataset | [EEG Emotion and Stress Recognition Dataset (Kaggle)](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) |
| ข้อมูลดิบ | 2,000 แถว 12 คอลัมน์ |
| ผู้เข้าร่วม | 50 คน รอบการบันทึกหมายเลข 1–5 อายุ 18–59 ปี (แถวข้อมูล: ชาย 1,001 / หญิง 999) |
| ช่วงเวลา | เช้า 670 · บ่าย 673 · เย็น 657 |
| ค่าว่าง / แถวซ้ำ | 0 / 0 |
| Features | 7 ตัว: age, gender, time_of_day, eeg_mean, eeg_std, eeg_max, eeg_min |
| คอลัมน์ที่ไม่ใช้เป็น Feature | subject_id, session_id (รหัสอ้างอิง), valence, arousal (เป็นป้ายคำตอบอีกชุดหนึ่ง) |
| การแปลงข้อความเป็นตัวเลข | gender: F=0, M=1 · time_of_day: morning=0, afternoon=1, evening=2 |
| คลาสคำตอบ | stress: 0 = Low (645), 1 = Medium (656), 2 = High (699) |
| Train / Test | 80 / 20, stratified, random_state=42 (1,600 / 400 แถว) |
| อัลกอริทึม | DecisionTreeClassifier, random_state=42 |
| โมเดล | Baseline (ค่าเริ่มต้น) และ Tuned (GridSearchCV) เทียบกับการเดาคลาสที่พบบ่อยที่สุดทุกครั้ง |
| การปรับพารามิเตอร์ | GridSearchCV, 5-fold stratified CV, 256 ชุดพารามิเตอร์, scoring = accuracy |
| ตัวชี้วัด | Accuracy, Precision, Recall, F1-score (macro), confusion matrix |

ชื่อคลาส Low / Medium / High ตั้งบนสมมติฐานว่าตัวเลขมากหมายถึงเครียดมาก

### พจนานุกรมข้อมูล

| คอลัมน์ | ชนิด | ช่วงค่า | ความหมาย |
| --- | --- | --- | --- |
| subject_id | จำนวนเต็ม | 1 – 50 | หมายเลขผู้เข้าร่วม |
| session_id | จำนวนเต็ม | 1 – 5 | หมายเลขรอบการบันทึก |
| age | จำนวนเต็ม | 18 – 59 | อายุ (ปี) |
| gender | ข้อความ | M, F | เพศ |
| time_of_day | ข้อความ | morning, afternoon, evening | ช่วงเวลาที่บันทึก |
| eeg_mean | ทศนิยม | -1.179 – 1.014 | ค่าเฉลี่ยของสัญญาณ EEG |
| eeg_std | ทศนิยม | 19.099 – 20.877 | ส่วนเบี่ยงเบนมาตรฐานของสัญญาณ EEG |
| eeg_max | ทศนิยม | 57.258 – 101.021 | ค่าสูงสุดของสัญญาณ EEG |
| eeg_min | ทศนิยม | -99.397 – -56.516 | ค่าต่ำสุดของสัญญาณ EEG |
| valence | จำนวนเต็ม | 0, 1, 2 | ระดับ Valence (อารมณ์เชิงลบถึงบวก) |
| arousal | จำนวนเต็ม | 0, 1, 2 | ระดับ Arousal (ความตื่นตัว) |
| stress | จำนวนเต็ม | 0, 1, 2 | ระดับความเครียด (คำตอบที่ต้องการทำนาย) |

## โครงสร้างโปรเจกต์

```text
EEG-Stress-Classification/
├── run_proj.py
├── load_data.py
├── plot_data.py
├── preprocess.py
├── decision_tree.py
├── fine_tune.py
├── dt_test.py
├── requirements.txt
├── data_/
├── result_csv/
├── result_plot/
└── model/
```

### ผลการจำแนก

| โมเดล | Accuracy | Precision | Recall | F1 (macro) | Depth | Leaves |
|---|---:|---:|---:|---:|---:|---:|
| เดา "High" ทุกครั้ง | 0.350 | 0.117 | 0.333 | 0.173 | - | - |
| Decision Tree, baseline | 0.383 | 0.381 | 0.382 | 0.381 | 38 | 600 |
| Decision Tree, tuned | 0.360 | 0.225 | 0.345 | 0.223 | 4 | 13 |

| คลาส (Tuned) | Precision | Recall | F1 |
|---|---:|---:|---:|
| Low | 0.000 | 0.000 | 0.000 |
| Medium | 0.308 | 0.092 | 0.141 |
| High | 0.367 | 0.943 | 0.528 |

**สรุปผล:** ทั้งสองโมเดลทำได้ใกล้เคียงการเดา Baseline จำข้อมูลฝึก (train accuracy = 1.000, test = 0.383) ส่วน Tuned ทำนายเป็น High เกือบทั้งหมด และไม่ทาย Low ถูกเลย

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_confusion_matrix_tuned.png" alt="Confusion matrix of the tuned model"></td>
    <td align="center" width="50%"><img src="result_plot/02_correlation.png" alt="Correlation heatmap"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix (Tuned)</b></td>
    <td align="center"><b>Correlation heatmap</b><br/>ไม่มี Feature ใดสัมพันธ์เชิงเส้นกับความเครียดอย่างชัดเจน</td>
  </tr>
</table>

---

### การปรับพารามิเตอร์ของ Decision Tree

| พารามิเตอร์ | ค่าที่ทดลอง |
|---|---|
| `max_depth` | 2, 3, 4, 6, 8, 10, 15, None |
| `min_samples_leaf` | 1, 5, 10, 20 |
| `min_samples_split` | 2, 10, 20, 50 |
| `criterion` | gini, entropy |

**พารามิเตอร์ที่ดีที่สุด:** `criterion=entropy`, `max_depth=4`, `min_samples_leaf=1`, `min_samples_split=2` (CV accuracy = 0.357)

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_depth_curve.png" alt="Accuracy vs max_depth"></td>
    <td align="center" width="50%"><img src="result_plot/06_compare_models.png" alt="Model comparison"></td>
  </tr>
  <tr>
    <td align="center"><b>Accuracy เทียบกับ max_depth</b><br/>เมื่อต้นไม้ลึกขึ้น train accuracy เพิ่ม แต่ validation accuracy ไม่เพิ่มตาม</td>
    <td align="center"><b>เปรียบเทียบ การเดา / Baseline / Tuned</b></td>
  </tr>
</table>

---

## เครื่องมือที่ใช้

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)

## การติดตั้งบน Windows

รันคำสั่ง PowerShell ต่อไปนี้ที่โฟลเดอร์หลักของโปรเจกต์ โดยใช้ **Python 3.10 แบบ 64-bit**

### 1. เตรียมสภาพแวดล้อม

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้งไลบรารี

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. ดาวน์โหลดข้อมูล

ดาวน์โหลดข้อมูลจาก [Kaggle](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) แล้ววางไฟล์ไว้ที่:

```text
data_/eeg_dataset.csv
```

### 4. รันโปรเจกต์

```powershell
.\.venv\Scripts\python.exe run_proj.py
```

## เอกสารอ้างอิง

[1] freshersstaff. *EEG Emotion and Stress Recognition Dataset*. Kaggle. https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset
