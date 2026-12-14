# ML-02-Clustering

โปรเจกต์จัดกลุ่มข้อมูลด้วย **K-Means** บนชุดข้อมูล **Mental Health Wearable** (สัญญาณ EEG, GSR และข้อมูลการใช้งานของนักศึกษา) ครอบคลุมขั้นตอนโหลดข้อมูล เตรียมฟีเจอร์ เลือกจำนวนกลุ่ม จัดกลุ่ม ประเมินผล และปรับพารามิเตอร์ ผลลัพธ์บันทึกเป็นไฟล์ CSV และกราฟ

> **สรุปผลสั้นๆ:** K-Means ไม่พบโครงสร้างกลุ่มที่ชัดเจนในข้อมูลชุดนี้ และกลุ่มที่ได้ไม่สัมพันธ์กับป้ายจริง (`Target`, `Emotional_State`, `Cognitive_State`) รายละเอียดและข้อสังเกตอยู่ในหัวข้อ Summary

### Dataset and Experiment Setup

| รายการ | ค่า |
|---|---|
| ชุดข้อมูล | `mental_health_wearable_data.csv` (500 แถว, 13 คอลัมน์, ไม่มีค่าที่หาย, ไม่มีแถวซ้ำ) |
| ช่วงเวลา | 2025-01-01 10:00 ถึง 2025-01-03 03:35 |
| ผู้เข้าร่วม | `Student_ID` 100 คน (อายุ 18–25 ปี) |
| ฟีเจอร์ที่ใช้จัดกลุ่ม (9 ตัว) | `EEG_1`–`EEG_4` (แตกจาก `EEG_Frequency_Bands`), `GSR_Values`, `Duration (minutes)`, `Age`, `PF_1`, `PF_2` (แตกจาก `Preprocessed_Features`) |
| ป้ายจริง (ใช้ตรวจผลเท่านั้น) | `Target` (0/1), `Emotional_State` (3 แบบ), `Cognitive_State` (3 แบบ) |
| การปรับสเกล | StandardScaler (ค่าตั้งต้น) |
| อัลกอริทึม | K-Means (`n_init=10`, `init=k-means++`, `random_state=42`) |
| เลือก k | Elbow และ Silhouette ที่ k = 2–10 |
| ลดมิติเพื่อแสดงผล | PCA เหลือ 2 มิติ (อธิบายความแปรปรวนได้ 25.8%) |

หมายเหตุ: การจัดกลุ่มเป็นแบบไม่มีผู้สอน (unsupervised) จึง **ไม่ใช้ป้ายจริงตอนฝึก** ใช้เทียบหลังจัดกลุ่มเท่านั้น ส่วน `Student_ID`, `Timestamp` และฟีเจอร์เชิงกลุ่ม (`Gender`, `Session_Type`, `Environmental_Context`) ไม่ได้อยู่ในฟีเจอร์หลัก (ทดลองเพิ่มเฉพาะในส่วน tuning)

## Project Structure

```
ML-02-Clustering/
├── k_cluster_run.py        # รันทั้งขั้นตอน
├── load_data.py            # โหลด CSV และแตก EEG / Preprocessed_Features เป็นคอลัมน์ตัวเลข
├── preprocess.py           # เลือกฟีเจอร์ และ scaler
├── k_mean.py               # K-Means, สแกน k, PCA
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
│   └── tuning_results.csv          # ผลทดลองปรับพารามิเตอร์
└── figures/
    ├── k_selection.png
    ├── pca_k2.png
    ├── pca_k3.png
    ├── cluster_profile.png
    └── tuning_scaler_k.png
```

### Choosing k

![Elbow และ Silhouette](figures/k_selection.png)

กราฟ Elbow ลดลงเรื่อยๆ โดยไม่มี "ข้อศอก" ที่ชัดเจน และค่า Silhouette อยู่ในช่วงแคบมาก (0.083–0.094) ไม่มี k ที่โดดเด่น จึงเลือกดูที่ **k = 2** (เทียบกับ `Target` ที่มี 2 คลาส) และ **k = 3** (เทียบกับสถานะที่มี 3 แบบ)

### Clustering Performance

ตัวชี้วัดภายใน (ไม่ใช้ป้าย) — Silhouette ยิ่งสูงยิ่งดี, Davies-Bouldin ยิ่งต่ำยิ่งดี

| k | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|
| 2 | 0.0867 | 3.126 | 49.24 |
| 3 | 0.0828 | 2.720 | 44.15 |

ตัวชี้วัดเทียบกับป้ายจริง — ARI และ NMI เข้าใกล้ 0 แปลว่ากลุ่มที่ได้ไม่ต่างจากการสุ่ม ส่วน Purity ต้องเทียบกับ **Majority baseline** (Purity ที่ได้จากการเดาคลาสที่พบมากสุดทั้งหมด) จึงจะรู้ว่าดีกว่าเดาหรือไม่

| k | ป้ายจริง | ARI | NMI | Purity | Majority baseline |
|---|---|---|---|---|---|
| 2 | Target | 0.0003 | 0.0017 | 0.524 | 0.502 |
| 2 | Emotional_State | -0.0019 | 0.0005 | 0.382 | 0.382 |
| 2 | Cognitive_State | 0.0112 | 0.0120 | 0.382 | 0.354 |
| 3 | Target | -0.0025 | 0.0001 | 0.506 | 0.502 |
| 3 | Emotional_State | -0.0018 | 0.0017 | 0.390 | 0.382 |
| 3 | Cognitive_State | 0.0004 | 0.0041 | 0.376 | 0.354 |

Purity สูงกว่า baseline เพียงเล็กน้อยทุกแถว (ต่างกันไม่เกิน 0.03) ซึ่งไม่ถือว่ามีนัยสำคัญ

![PCA k=2: ป้ายจริง vs K-Means](figures/pca_k2.png)

ในกราฟ PCA จุดของทั้งสองคลาสปนกันทั่วพื้นที่ ส่วนเส้นแบ่งของ K-Means ตัดข้อมูลเป็นสองซีกตาม PC1 ซึ่งไม่ตรงกับการแบ่งของ `Target` (PCA สองมิติอธิบายความแปรปรวนได้เพียง 25.8% ภาพนี้จึงเป็นเพียงมุมมองหนึ่ง)

กราฟ `figures/cluster_profile.png` แสดงค่าเฉลี่ยของแต่ละฟีเจอร์ในแต่ละกลุ่มที่ k = 3 กลุ่มต่างกันบ้างเล็กน้อยในบางฟีเจอร์ (เช่น `EEG_3` ที่ -0.88 ถึง +0.64 ส่วนเบี่ยงเบนมาตรฐาน) แต่ความต่างนี้เกิดจากการที่ K-Means ต้องแบ่งข้อมูลให้ได้ k กลุ่มเสมอ ไม่ได้บอกว่ามีกลุ่มธรรมชาติอยู่จริง

### Fine-Tuning K-Means Parameters

| พารามิเตอร์ที่ทดลอง | ค่าที่ลอง | ผลที่พบ |
|---|---|---|
| scaler | Standard, MinMax, Robust, ไม่ปรับ | แบบที่ปรับสเกล Silhouette 0.083–0.096 ใกล้เคียงกัน ส่วน "ไม่ปรับ" ได้ 0.41 ที่ k = 2 (ดูหมายเหตุ) |
| n_clusters | 2, 3, 4, 5 | Silhouette ไม่ต่างกันมากเมื่อปรับสเกลแล้ว |
| init | `k-means++`, `random` | ไม่ต่างกันอย่างมีนัยสำคัญ |
| n_init | 1, 10, 50 | Silhouette ที่ k = 2 อยู่ที่ 0.0867–0.0873 |
| algorithm | `lloyd`, `elkan` | ได้ผลเท่ากันทุกกรณี |
| ฟีเจอร์เชิงกลุ่ม (one-hot) | เพิ่ม Gender, Session_Type, Environmental_Context | Silhouette สูงขึ้นเป็น 0.115–0.132 แต่ ARI/NMI ยังเข้าใกล้ 0 |

![ผลของ scaler และ k](figures/tuning_scaler_k.png)

**หมายเหตุเรื่อง "ไม่ปรับสเกล":** Silhouette 0.41 ที่ดูสูงเกิดจากฟีเจอร์ที่มีหน่วยใหญ่ครอบงำระยะทาง (`Duration (minutes)` มีส่วนเบี่ยงเบนมาตรฐาน 9.22 ขณะที่ `PF_1`, `PF_2` มีเพียง 0.30 และ 0.29) ไม่ได้แปลว่ากลุ่มดีขึ้น ARI ของแถวนี้ยังเป็น -0.002 ผมจึงไม่นำมาเป็นผลหลัก ส่วนการที่ Silhouette สูงขึ้นเมื่อเพิ่มฟีเจอร์เชิงกลุ่มก็น่าจะมาจากฟีเจอร์แบบ 0/1 ที่แยกจุดออกจากกัน ไม่ใช่โครงสร้างที่เกี่ยวกับป้ายจริง

สรุปการปรับพารามิเตอร์: **ไม่ช่วยให้กลุ่มสัมพันธ์กับป้ายจริงมากขึ้น**

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c)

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

วางไฟล์ไว้ที่ `data/mental_health_wearable_data.csv` (มีอยู่ใน repository แล้ว)

### 4. Run

```bash
python k_cluster_run.py
```

ผลลัพธ์จะถูกบันทึกในโฟลเดอร์ `results/` และ `figures/`

## Summary

- ข้อมูลทั้ง 500 แถวสะอาด แต่ **K-Means ไม่พบกลุ่มที่แยกกันชัด**: Silhouette ต่ำ (ประมาณ 0.08–0.09) ไม่มีจุดหักของ Elbow และ ARI/NMI เทียบกับ `Target`, `Emotional_State`, `Cognitive_State` เข้าใกล้ 0
- ฟีเจอร์แทบไม่สัมพันธ์กัน (สหสัมพันธ์สัมบูรณ์สูงสุดระหว่างฟีเจอร์กับ `Target` หรือกันเองไม่เกิน 0.133) และฟีเจอร์ตัวเลขทุกตัว (EEG, GSR, PF) เข้ากับการกระจายแบบสม่ำเสมอ (Kolmogorov–Smirnov test ได้ p-value 0.14–0.99 จึงปฏิเสธไม่ได้) เข้าได้กับข้อมูลที่สร้างขึ้นแบบสุ่ม ซึ่งอธิบายได้ว่าทำไมไม่มีโครงสร้างให้จับ (เป็นข้อสังเกตจากตัวเลข ไม่ได้ยืนยันที่มาของชุดข้อมูล)
- การปรับ scaler, k, init, n_init และ algorithm ไม่เปลี่ยนข้อสรุปนี้
- แนวทางต่อยอด: ลองอัลกอริทึมอื่น (DBSCAN, Gaussian Mixture, Hierarchical), สร้างฟีเจอร์ใหม่จากสัญญาณ EEG (เช่น อัตราส่วนระหว่างแถบความถี่) หรือใช้ข้อมูลตามช่วงเวลาของผู้เข้าร่วมแต่ละคน และตรวจที่มาของชุดข้อมูลก่อนตีความผล

## References

1. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
2. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
3. รูปแบบการนำเสนอรายงานอ้างอิงจาก [aproot-en/Machine-Learning, ML-02-Clustering](https://github.com/aproot-en/Machine-Learning/blob/main/ML-02-Clustering/README.md)
