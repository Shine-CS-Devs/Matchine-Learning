# ML-02-Clustering

โปรเจกต์จัดกลุ่มข้อมูลด้วย **K-Means** บนชุดข้อมูล **Mental Health Monitor using Wearable IoT Sensors** ซึ่งเป็นสัญญาณ EEG, GSR และข้อมูลการใช้งานของนักศึกษา ครอบคลุมตั้งแต่การโหลดข้อมูล เตรียมฟีเจอร์ เลือกจำนวนกลุ่ม จัดกลุ่ม ประเมินผล ไปจนถึงปรับพารามิเตอร์ ผลลัพธ์บันทึกเป็นไฟล์ CSV และกราฟ

---

## Dataset and Experiment Setup

| รายการ | รายละเอียด |
|---|---|
| ชุดข้อมูล | [Mental Health Monitor using Wearable IoT Sensors (Kaggle)](https://www.kaggle.com/datasets/ziya07/mental-health-monitor-using-wearable-iot-sensors) |
| ขนาดข้อมูล | 500 แถว, 13 คอลัมน์ (ไม่มีค่าที่หาย และไม่มีแถวซ้ำ) |
| ช่วงเวลาที่บันทึก | 2025-01-01 10:00 ถึง 2025-01-03 03:35 |
| ผู้เข้าร่วม | 100 คน (`Student_ID`) อายุ 18–25 ปี |
| ฟีเจอร์ที่ใช้จัดกลุ่ม (9 ตัว) | `EEG_1`–`EEG_4` (แยกจาก `EEG_Frequency_Bands`), `GSR_Values`, `Duration (minutes)`, `Age`, `PF_1`, `PF_2` (แยกจาก `Preprocessed_Features`) |
| ป้ายจริง (ใช้ตรวจผลหลังจัดกลุ่ม) | `Target` (2 คลาส), `Emotional_State` (3 แบบ), `Cognitive_State` (3 แบบ) |
| การปรับสเกล | StandardScaler |
| อัลกอริทึม | K-Means (`n_init=10`, `init=k-means++`, `random_state=42`) |
| การเลือก k | Elbow และ Silhouette ที่ k = 2–10 |
| ลดมิติเพื่อแสดงผล | PCA 2 มิติ (อธิบายความแปรปรวนได้ 25.8%) |

การจัดกลุ่มเป็นแบบไม่มีผู้สอน จึงไม่ใช้ป้ายจริงในการฝึกโมเดล และไม่ใช้ `Student_ID`, `Timestamp` หรือฟีเจอร์เชิงกลุ่ม (`Gender`, `Session_Type`, `Environmental_Context`) เป็นฟีเจอร์หลัก

---

## Project Structure

```
ML-02-Clustering/
├── k_cluster_run.py        # รันทั้งขั้นตอน
├── load_data.py            # โหลด CSV และแยก EEG / Preprocessed_Features เป็นตัวเลข
├── preprocess.py           # เลือกฟีเจอร์และปรับสเกล
├── k_mean.py               # K-Means, สแกนค่า k, PCA
├── evaluation.py           # Silhouette, Davies-Bouldin, Calinski-Harabasz, ARI, NMI, Purity
├── tune_kmean.py           # ทดลองปรับพารามิเตอร์
├── plot_result.py          # สร้างกราฟ
├── requirements.txt
├── data/
│   └── mental_health_wearable_data.csv
├── results/
│   ├── k_selection.csv             # inertia และ silhouette ของแต่ละ k
│   ├── clustering_performance.csv  # ตัวชี้วัดที่ k = 2, 3
│   ├── cluster_assignments.csv     # กลุ่มที่แต่ละแถวถูกจัดเข้า
│   └── tuning_results.csv          # ผลการปรับพารามิเตอร์
└── figures/
    ├── k_selection.png
    ├── pca_k2.png
    ├── pca_k3.png
    ├── cluster_profile.png
    └── tuning_scaler_k.png
```

---

## Results

### 1. การเลือกจำนวนกลุ่ม (k)

![Elbow และ Silhouette](figures/k_selection.png)

*กราฟ Elbow ลดลงต่อเนื่องโดยไม่มีจุดหักชัดเจน และค่า Silhouette อยู่ในช่วงแคบ (0.083–0.094) จึงไม่มีค่า k ที่เหมาะที่สุดอย่างชัดเจน งานนี้เลือกดูที่ k = 2 เทียบกับ `Target` และ k = 3 เทียบกับสถานะ 3 แบบ*

### 2. ประสิทธิภาพการจัดกลุ่ม

**ตัวชี้วัดภายใน** (Silhouette ยิ่งสูงยิ่งดี, Davies-Bouldin ยิ่งต่ำยิ่งดี)

| k | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|:-:|:-:|:-:|:-:|
| 2 | 0.0867 | 3.126 | 49.24 |
| 3 | 0.0828 | 2.720 | 44.15 |

**เทียบกับป้ายจริง** (Majority baseline คือ Purity ที่ได้จากการเดาคลาสที่พบมากที่สุดทั้งหมด ใช้เป็นเกณฑ์เทียบ)

| k | ป้ายจริง | ARI | NMI | Purity | Majority baseline |
|:-:|---|:-:|:-:|:-:|:-:|
| 2 | Target | 0.0003 | 0.0017 | 0.524 | 0.502 |
| 2 | Emotional_State | -0.0019 | 0.0005 | 0.382 | 0.382 |
| 2 | Cognitive_State | 0.0112 | 0.0120 | 0.382 | 0.354 |
| 3 | Target | -0.0025 | 0.0001 | 0.506 | 0.502 |
| 3 | Emotional_State | -0.0018 | 0.0017 | 0.390 | 0.382 |
| 3 | Cognitive_State | 0.0004 | 0.0041 | 0.376 | 0.354 |

*ค่า ARI และ NMI เข้าใกล้ 0 ทุกแถว และ Purity สูงกว่า baseline ไม่เกิน 0.03 แสดงว่ากลุ่มที่ได้ไม่สัมพันธ์กับป้ายจริง*

![PCA k=2](figures/pca_k2.png)

*กราฟ PCA เมื่อ k = 2 ด้านซ้ายคือป้าย `Target` จริง ด้านขวาคือกลุ่มจาก K-Means จุดของทั้งสองคลาสปนกันทั่วพื้นที่ ขณะที่ K-Means แบ่งข้อมูลเป็นสองซีกตามแกน PC1 ซึ่งไม่ตรงกับการแบ่งของป้ายจริง*

![Cluster profile](figures/cluster_profile.png)

*ค่าเฉลี่ยของแต่ละฟีเจอร์ในแต่ละกลุ่มเมื่อ k = 3 (หน่วยเป็นส่วนเบี่ยงเบนมาตรฐาน) กลุ่มต่างกันบ้างในบางฟีเจอร์ เช่น `EEG_3` แต่เป็นผลจากการที่ K-Means ต้องแบ่งข้อมูลให้ได้ k กลุ่มเสมอ ไม่ได้แสดงว่ามีกลุ่มตามธรรมชาติ*

### 3. การปรับพารามิเตอร์ K-Means

| พารามิเตอร์ | ค่าที่ทดลอง | ผลที่พบ |
|---|---|---|
| scaler | Standard, MinMax, Robust, ไม่ปรับ | แบบที่ปรับสเกล Silhouette 0.083–0.096 ใกล้เคียงกัน |
| n_clusters | 2, 3, 4, 5 | ไม่ต่างกันมากเมื่อปรับสเกลแล้ว |
| init | `k-means++`, `random` | ไม่ต่างกันอย่างมีนัยสำคัญ |
| n_init | 1, 10, 50 | Silhouette ที่ k = 2 อยู่ที่ 0.0867–0.0873 |
| algorithm | `lloyd`, `elkan` | ได้ผลเท่ากันทุกกรณี |
| เพิ่มฟีเจอร์เชิงกลุ่ม (one-hot) | Gender, Session_Type, Environmental_Context | Silhouette เพิ่มเป็น 0.115–0.132 แต่ ARI/NMI ยังเข้าใกล้ 0 |

![ผลของ scaler และ k](figures/tuning_scaler_k.png)

*กรณีไม่ปรับสเกลได้ Silhouette สูงถึง 0.41 ที่ k = 2 แต่เกิดจาก `Duration (minutes)` ที่มีหน่วยใหญ่ (ส่วนเบี่ยงเบนมาตรฐาน 9.22 เทียบกับ 0.30 ของ `PF_1`) ครอบงำการคำนวณระยะทาง จึงไม่ได้แปลว่ากลุ่มดีขึ้น (ARI ยังเป็น -0.002) ส่วน Silhouette ที่เพิ่มขึ้นเมื่อเติมฟีเจอร์เชิงกลุ่มน่าจะมาจากค่า 0/1 ที่ช่วยแยกจุดออกจากกัน ไม่ได้เกี่ยวกับป้ายจริง*

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c)

---

## Installation

ต้องใช้ Python 3.10 ขึ้นไป

### 1. Set Up

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
```

### 2. Install

```bash
pip install -r requirements.txt
```

### 3. Dataset

วางไฟล์ไว้ที่ `data/mental_health_wearable_data.csv` (ดาวน์โหลดได้จาก [Kaggle](https://www.kaggle.com/datasets/ziya07/mental-health-monitor-using-wearable-iot-sensors))

### 4. Run

```bash
python k_cluster_run.py
```

ผลลัพธ์จะถูกบันทึกในโฟลเดอร์ `results/` และ `figures/`

---

## Summary

- **ไม่พบกลุ่มที่แยกกันชัดเจน:** Silhouette ต่ำ (ประมาณ 0.08–0.09) กราฟ Elbow ไม่มีจุดหัก และ ARI/NMI เทียบกับ `Target`, `Emotional_State`, `Cognitive_State` เข้าใกล้ 0
- **ลักษณะของข้อมูล:** ฟีเจอร์แทบไม่สัมพันธ์กัน (สหสัมพันธ์สัมบูรณ์สูงสุดไม่เกิน 0.133) และฟีเจอร์ตัวเลขทุกตัวเข้ากับการกระจายแบบสม่ำเสมอ (Kolmogorov–Smirnov test ได้ p-value 0.14–0.99) ซึ่งสอดคล้องกับข้อมูลที่สร้างขึ้นแบบสุ่ม จึงไม่มีโครงสร้างกลุ่มให้ K-Means จับได้
- **การปรับพารามิเตอร์:** การเปลี่ยน scaler, k, init, n_init และ algorithm ไม่เปลี่ยนข้อสรุปนี้
- **แนวทางต่อยอด:** ลองอัลกอริทึมอื่น เช่น DBSCAN, Gaussian Mixture, Hierarchical Clustering และสร้างฟีเจอร์ใหม่จากสัญญาณ EEG เช่น อัตราส่วนระหว่างแถบความถี่

---

## References

1. ziya07 (Kaggle). *Mental Health Monitor using Wearable IoT Sensors* (ชุดข้อมูล). Kaggle. https://www.kaggle.com/datasets/ziya07/mental-health-monitor-using-wearable-iot-sensors
2. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
3. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
