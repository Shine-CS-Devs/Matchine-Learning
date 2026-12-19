# ML-02-Clustering

โปรเจกต์ใช้ K-Means จัดกลุ่มนักศึกษาจากข้อมูลการศึกษาและผลลัพธ์ด้านอาชีพ ครอบคลุมการโหลดข้อมูล เตรียมข้อมูล จัดกลุ่ม ประเมินผล และปรับพารามิเตอร์ ผลลัพธ์บันทึกเป็นไฟล์ .csv และแสดงเป็นกราฟ

### Dataset และการตั้งค่าการทดลอง

| รายการ | ค่า |
| --- | --- |
| Dataset | [Education & Career Success (Kaggle)](https://www.kaggle.com/datasets/adilshamim8/education-and-career-success) [1], ไฟล์ `education_career_success.csv` |
| ขนาด | 400 นักศึกษา, 19 คอลัมน์, ไม่มีค่าว่าง, ไม่มีแถวซ้ำ |
| ตัวแปรเฉลย (ใช้เทียบผลเท่านั้น) | `Current_Job_Level`: Mid 261, Entry 80, Senior 59 |
| ตัดออก | `Student_ID` (ตัวระบุ), `Entrepreneurship` (ค่า "No" ทั้ง 400 แถว) |
| Feature | 14 ตัวแปรตัวเลข: Age, High_School_GPA, SAT_Score, University_GPA, Internships_Completed, Projects_Completed, Certifications, Soft_Skills_Score, Networking_Score, Job_Offers, Starting_Salary, Career_Satisfaction, Years_to_Promotion, Work_Life_Balance |
| ใช้อธิบาย cluster | `Gender`, `Field_of_Study` (ไม่ใช้เป็น feature) |
| Scaling | StandardScaler (mean 0, std 1) |
| Algorithm | K-Means [2] (init k-means++ [3]), n_init=10, random_state=42, ใช้ scikit-learn [8] |
| Models | k = 3 (เทียบ Entry / Mid / Senior) และ k = 2 (เปรียบเทียบ) |
| การเลือก k | Elbow (inertia) + silhouette [4], k = 2–10 |
| Visualization | PCA 2D (PC1 + PC2 อธิบาย 94.6% ของความแปรปรวน) |

### ข้อสังเกตจากข้อมูล

- Feature ตัวเลขสัมพันธ์กันสูงมาก: 13 ตัว (ไม่รวม Age) มี 66 จาก 78 คู่ที่ |r| > 0.9 ข้อมูลจึงเรียงตัวอยู่บนแกนเดียวคือ "ระดับความสำเร็จ" (PC1 อธิบาย 87.7%)
- เงินเดือน, GPA, จำนวนข้อเสนองาน และความพึงพอใจเพิ่มขึ้นตามระดับงาน ส่วนเวลาเลื่อนตำแหน่งและ Work-Life Balance ลดลง
- Outlier ตามกฎ IQR มีใน Certifications (60 แถว), Internships (10 แถว) และ Work_Life_Balance (1 แถว) ทุกค่าเป็นไปได้จริงจึงเก็บไว้
- Finance (5), Education (3), Nursing (3) มีข้อมูลน้อยเกินกว่าจะสรุปรายสาขา

## Project Structure

```text
clustering/
├── k_cluster_run.py      # รันทั้งโปรเจกต์
├── load_data.py          # Step 1: อ่านข้อมูล + ตรวจคุณภาพ -> results/edu_raw.csv
├── preprocess.py         # Step 2: ตัดคอลัมน์ + ตรวจ outlier -> results/edu_features.csv
├── k_mean.py             # Step 3: elbow + K-Means + PCA -> results/cluster_result.csv
├── evaluation.py         # Step 4: metrics -> results/evaluation.csv
├── tune_kmean.py         # Step 5: ปรับพารามิเตอร์ -> results/tuning_*.csv
├── plot_result.py        # Step 6: อ่าน csv -> figures/*.png
├── requirements.txt      # Python packages
├── data/                 # education_career_success.csv
├── results/              # ไฟล์ผลลัพธ์ .csv
└── figures/              # กราฟ .png
```

### Clustering Performance

| Model | เทียบกับ | Silhouette | Davies-Bouldin | ARI | NMI | Purity |
|---|---|---:|---:|---:|---:|---:|
| K-Means, k = 3 | Job level (3 ระดับ) | 0.459 | 0.755 | **0.558** | **0.687** | **0.853** |
| K-Means, k = 2 | Job level (3 ระดับ) | **0.487** | 0.757 | 0.147 | 0.318 | 0.653 |

เกณฑ์ประเมิน: Silhouette [4], Davies-Bouldin [5], Calinski-Harabasz [6], Adjusted Rand Index [7], NMI และ Purity

**สรุป:** k = 2 มี silhouette สูงกว่า แต่ไม่ตรงกับระดับงาน (ARI 0.147) เพราะรวม Mid เข้ากับ Entry หรือ Senior ส่วน k = 3 จับ Entry และ Senior ได้ถูก 100% และมี purity 85.3%

### โปรไฟล์ของแต่ละ cluster (k = 3)

| Cluster | จำนวน | Job level จริง | เงินเดือนเฉลี่ย | University GPA | Job Offers | ปีถึงเลื่อนตำแหน่ง | สาขาหลัก |
|---|---:|---|---:|---:|---:|---:|---|
| 0 | 80 | Entry 100% | 48,725 | 3.02 | 0.9 | 4.96 | Arts, Psychology, Business |
| 1 | 191 | Mid 100% | 80,293 | 3.40 | 2.4 | 2.98 | Law, Engineering, Business |
| 2 | 129 | Mid 54.3% / Senior 45.7% | 122,411 | 3.77 | 4.3 | 1.54 | Computer Science, Medicine, Engineering |

<table>
  <tr>
    <td align="center"><img src="figures/4_cluster_pca_k3.png" alt="PCA ของ job level จริงเทียบกับ K-Means"></td>
  </tr>
  <tr>
    <td align="center"><b>PCA: job level จริง vs K-Means (k = 3)</b><br/>Entry และ Senior แยกจากกันชัดเจน ส่วน Mid ที่อยู่ปลายขวาถูกจัดรวมกับ Senior</td>
  </tr>
</table>

**Mid 70 คนที่อยู่ cluster 2:** มีเงินเดือนเฉลี่ย 106,386 (Mid ที่เหลือ 80,293), GPA 3.68 (3.40), ใบรับรอง 3.24 ใบ (2.44) และกระจุกในสาขา Medicine (14) กับ Computer Science (12) K-Means จึงจัดกลุ่มตามระดับผลลัพธ์ มากกว่าตำแหน่งงานตามชื่อ

**เพศ:** สัดส่วนผู้หญิงใน cluster 0, 1, 2 คือ 21.2%, 52.9%, 63.6% (ภาพรวมชายหญิงเท่ากัน) เป็นข้อสังเกตเชิงพรรณนาเท่านั้น ไม่ได้บอกสาเหตุ

---
### ปรับพารามิเตอร์ K-Means

| Parameter | ค่าที่ทดสอบ | ผลที่พบ |
|---|---|---|
| `scaler` | standard, minmax, robust | robust ให้ ARI ที่ k = 3 สูงสุด (0.632) แต่ silhouette ต่ำกว่า standard เล็กน้อย (0.451 เทียบ 0.459) |
| `n_clusters` | 2, 3, 4, 5, 6 | k = 4 ได้ purity 0.9975 เพราะแบ่ง Mid เป็น 2 กลุ่มย่อย (ผลลัพธ์ปานกลาง / สูง) |
| `n_init` | 1, 10, 20 | n_init = 1 ไม่เสถียร (inertia std 87.6, ARI std 0.067) ส่วน n_init ≥ 10 ได้ผลเท่ากันทุก seed |
| `init` | k-means++, random | เท่ากันเมื่อ n_init ≥ 10 |
| `max_iter` | 10, 100, 300 | ผลเท่ากันทั้งหมด K-Means ลู่เข้าภายใน 10 รอบ |
| `algorithm` | lloyd, elkan | ผลเท่ากัน |

การเลือกค่าที่ดีที่สุดใช้ silhouette โดยพิจารณาเฉพาะ n_init ≥ 10 เพราะ n_init = 1 ให้ผลขึ้นกับ seed

**สรุป:** โมเดลที่ปรับแล้ว (standard, k-means++, n_init = 20) ได้ผลเท่ากับโมเดลตั้งต้น การเปลี่ยน k หรือ scaler มีผลมากกว่าพารามิเตอร์ของอัลกอริทึม

<table>
  <tr>
    <td align="center"><img src="figures/11_tuning_scaler_k.png" alt="ผลของ scaler และ k"></td>
  </tr>
  <tr>
    <td align="center"><b>Scaler และ k</b><br/>Silhouette สูงสุดที่ k = 2 แต่ ARI และ purity ดีที่สุดที่ k = 3–4</td>
  </tr>
</table>

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

รันคำสั่งต่อไปนี้ใน PowerShell จากโฟลเดอร์โปรเจกต์ ใช้ **Python 3.10 แบบ 64-bit**

### 1. Set Up

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Dataset

ดาวน์โหลดไฟล์ `education_career_success.csv` จาก [Kaggle](https://www.kaggle.com/datasets/adilshamim8/education-and-career-success) แล้ววางไว้ที่ `data/education_career_success.csv`

### 4. Run

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```

## Summary

K-Means จัดนักศึกษา 400 คนเป็น 3 กลุ่มตามระดับความสำเร็จด้านอาชีพ: Entry, Mid และ Senior/Mid ผลงานสูง กลุ่ม Entry และ Senior แยกได้ถูกต้อง 100% แต่ Mid 70 คนที่มีผลลัพธ์ใกล้เคียง Senior ถูกจัดรวมกับ Senior ได้ ARI 0.558 และ purity 85.3% Feature สัมพันธ์กันสูง ข้อมูลจึงเรียงตัวอยู่บนแกนเดียว การเพิ่ม k เป็น 4 แยก Mid ได้ละเอียดขึ้น ส่วนการปรับพารามิเตอร์ของอัลกอริทึมไม่เปลี่ยนผล

## References

[1] adilshamim8. (n.d.). *Education & Career Success* [Data set]. Kaggle. https://www.kaggle.com/datasets/adilshamim8/education-and-career-success

[2] Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory, 28*(2), pp. 129–137.

[3] Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. In *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*, pp. 1027–1035.

[4] Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, pp. 53–65.

[5] Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-1*(2), pp. 224–227.

[6] Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. *Communications in Statistics, 3*(1), pp. 1–27.

[7] Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification, 2*(2), pp. 193–218.

[8] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, pp. 2825–2830.
