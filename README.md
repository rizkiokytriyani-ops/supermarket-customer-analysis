# 🛒 Supermarket Customer Analysis

Analisis karakteristik dan perilaku pembelian konsumen menggunakan **K-Means Clustering** dan **Association Rule Mining (Apriori)** pada data transaksi supermarket.

## 🎯 Project Overview

Project ini menggabungkan dua pendekatan analitik:

1. **K-Means Clustering** untuk mengelompokkan customer berdasarkan karakteristik perilaku pembelian.
2. **Apriori Association Rule Mining** untuk menemukan pola produk yang cenderung muncul bersama pada setiap cluster.

Dataset tidak memiliki variabel harga atau nilai transaksi, sehingga analisis **tidak menggunakan monetary/spending value**.

## 📊 Dataset

Dataset yang digunakan adalah **Groceries Dataset** dengan:

- 38,765 baris item
- 3,898 customer unik
- 728 tanggal transaksi
- 167 produk unik
- 14,963 transaction baskets

Variabel:

| Variable | Description |
|---|---|
| `Member_number` | Customer identifier |
| `Date` | Transaction date |
| `itemDescription` | Product purchased |

> Letakkan file `Groceries_dataset.csv` di folder `data/` sebelum menjalankan dashboard.

## 🔬 Methodology

### 1. Customer Feature Construction

Empat fitur digunakan:

- **Frequency** — jumlah tanggal transaksi unik per customer.
- **Total Items** — jumlah seluruh item yang tercatat.
- **Product Diversity** — jumlah produk unik yang pernah dibeli.
- **Recency** — jarak hari dari transaksi terakhir ke tanggal referensi.

Fitur distandardisasi menggunakan z-score.

### 2. K-Means Clustering

Kandidat jumlah cluster: **K = 2–10**.

Hasil evaluasi:

- Elbow Method → kandidat **K = 4**
- Silhouette Score → **K = 2**
- Silhouette Score pada K = 2 → **0.4213**

Karena itu, model akhir menggunakan **2 cluster**.

### 3. Cluster Profile

| Measure | Cluster 0 | Cluster 1 |
|---|---:|---:|
| Customers | 1,724 | 2,174 |
| Avg. Frequency | 5.46 | 2.55 |
| Avg. Total Items | 14.65 | 6.21 |
| Avg. Product Diversity | 12.85 | 5.80 |
| Avg. Recency | 107.14 | 251.59 |
| Baskets | 9,415 | 5,548 |

**Interpretation:** Cluster 0 memiliki aktivitas pembelian yang relatif lebih tinggi dan lebih baru, sedangkan Cluster 1 memiliki aktivitas yang relatif lebih rendah dan lebih lama.

### 4. Association Rule Mining

Basket dibentuk berdasarkan kombinasi:

`Member_number + Date`

Apriori dilakukan secara terpisah untuk setiap cluster.

Final threshold:

- Minimum support = **0.003**
- Minimum confidence = **0.10**
- Positive association = **Lift > 1**

Hasil:

| Cluster | Association Rules | Rules with Lift > 1 |
|---|---:|---:|
| Cluster 0 | 61 | 9 |
| Cluster 1 | 25 | 7 |

Contoh association rules dengan lift tinggi:

| Cluster | Rule | Lift |
|---|---|---:|
| 0 | chocolate → rolls/buns | 1.198 |
| 0 | sausage → yogurt | 1.170 |
| 0 | citrus fruit → yogurt | 1.162 |
| 1 | fruit/vegetable juice → rolls/buns | 1.336 |
| 1 | UHT-milk → whole milk | 1.215 |
| 1 | butter → soda | 1.171 |

## 🖥️ Interactive Streamlit Dashboard

Dashboard menyediakan:

- **Overview** — ringkasan dataset dan key insights.
- **Customer Segmentation** — cluster profile, PCA visualization, dan feature comparison.
- **Basket Analysis** — distribusi basket dan informasi transaksi.
- **Association Rules** — filter cluster, minimum lift, top rules, support-confidence plot, dan lift ranking.
- **Methodology** — ringkasan pipeline dan parameter model.

## 🚀 How to Run

### 1. Clone repository

```bash
git clone https://github.com/rizkiokytriyani-ops/supermarket-customer-analysis.git
cd supermarket-customer-analysis
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Place the dataset

Simpan:

```text
data/Groceries_dataset.csv
```

### 4. Run Streamlit

```bash
streamlit run app.py
```

## 📁 Repository Structure

```text
supermarket-customer-analysis/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── README.md
│
└── notebooks/
    └── Final_Project_DMV.ipynb
```

## 👥 Authors

- Rizki Okytriyani
- Dyah Nandia Putri
- Thirafio Azka Dhifan Akbar

## 📌 Notes

This repository is developed as an academic data mining and visualization project. The dashboard is designed to communicate both customer-level segmentation and cluster-specific product association patterns.
