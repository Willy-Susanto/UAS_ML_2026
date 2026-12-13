# UAS Pembelajaran Mesin: Preferensi Belajar dan Prediksi IPK

Proyek ini berisi dua model dari survei preferensi belajar framework Felder Silverman (32 item Likert):

| Proyek | Target | Model | Notebook |
|---|---|---|---|
| A. Klasifikasi | Label Active, Reflective, atau Setara | SVM dan Random Forest | `notebook/Notebook_A_Klasifikasi.ipynb` |
| B. Regresi | IPK numerik | Linear Regression dan Random Forest Regressor | `notebook/Notebook_B_Regresi_IPK.ipynb` |

## Struktur folder

```
.
├── dataset/
│   ├── Dataset_klasifikasi.csv
│   └── Dataset_regresi.csv
├── figures_and_outputs/
│   ├── A_distribusi_label.png
│   ├── A_confusion_matrix.png
│   ├── B_distribusi_ipk_korelasi.png
│   └── B_aktual_vs_prediksi.png
├── models/
│   ├── Model_klasifikasi.joblib
│   └── Model_regresi.joblib
├── notebook/
│   ├── Notebook_A_Klasifikasi.ipynb
│   └── Notebook_B_Regresi_IPK.ipynb
├── report/
│   └── Laporan_UAS
├── streamlit/
│   └── app.py
├── .gitignore
├── anggota_dan_tautan.txt
├── README.md
└── requirements.txt
```

| Folder atau berkas | Keterangan |
|---|---|
| `dataset/` | Dataset siap model setelah cleaning, tanpa ID (klasifikasi 192 baris, regresi 173 baris) |
| `figures_and_outputs/` | Grafik EDA dan evaluasi dari output notebook |
| `models/` | Model terpilih: SVM dengan StandardScaler dan Random Forest Regressor |
| `notebook/` | Pemeriksaan data, cleaning, EDA, training, dan evaluasi kedua proyek |
| `report/` | Laporan gabungan |
| `streamlit/app.py` | Aplikasi Streamlit dengan tab Klasifikasi dan tab Regresi |
| `anggota_dan_tautan.txt` | Anggota, pembagian tugas, dan tautan |

Folder `dataset/` dan file survei mentah tidak diunggah ke repository karena memuat respons responden.

## Menjalankan notebook

1. Letakkan `Survei_Gaya_Belajar_IPS_IPK_NO_PII.xlsx` di folder `notebook/`.
2. Pasang paket:
   ```
   pip install -r requirements.txt
   ```
3. Buka notebook, lalu jalankan Restart Kernel and Run All Cells.
4. Notebook menyimpan file csv dan joblib di folder `notebook/`. Pindahkan file tersebut ke `dataset/` dan `models/`.

## Menjalankan aplikasi

Dari folder utama proyek:

```
pip install -r requirements.txt
streamlit run streamlit/app.py
```

Aplikasi mencari model di folder `models/`, lalu di folder `streamlit/` dan subfoldernya. Saat deploy di Streamlit Community Cloud, isi Main file path dengan `streamlit/app.py` dan pilih Python 3.12 pada Advanced settings.

Model dilatih dengan Python 3.12.6, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5, dan joblib 1.6.0. Versi tersebut dikunci di `requirements.txt` agar file joblib dapat dimuat dengan hasil yang sama.

## Catatan

1. Aplikasi tidak meminta identitas dan tidak menyimpan jawaban.
2. Prediksi IPK bukan IPK resmi dan bukan jaminan akademik.
3. Label klasifikasi dihitung dari item survei, sehingga model meniru aturan skoring dan tidak membuktikan teori gaya belajar.
