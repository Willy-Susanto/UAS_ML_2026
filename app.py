from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

FOLDER = Path(__file__).parent

PERTANYAAN = {
    "FS_Q01": 'Saya memahami materi lebih cepat ketika dapat mendiskusikannya atau mengerjakan sesuatu secara aktif.',
    "FS_Q02": 'Belajar bersama atau memecahkan masalah secara kolaboratif membantu saya memahami konsep.',
    "FS_Q03": 'Saya suka mencoba segera setelah mendapatkan penjelasan baru.',
    "FS_Q04": 'Saya sering memperoleh pemahaman ketika menjelaskan ide kepada orang lain.',
    "FS_Q05": 'Saya lebih suka memikirkan materi secara mendalam sebelum membicarakan atau menerapkannya.',
    "FS_Q06": 'Saya membutuhkan waktu sendiri untuk memahami konsep baru.',
    "FS_Q07": 'Saya cenderung mengamati dan menganalisis sebelum ikut mencoba.',
    "FS_Q08": 'Saya lebih nyaman menyusun pemahaman secara internal sebelum berdiskusi.',
    "FS_Q09": 'Saya lebih menyukai fakta, data, contoh nyata, dan prosedur yang jelas.',
    "FS_Q10": 'Saya merasa terbantu ketika tugas memiliki langkah dan kriteria yang konkret.',
    "FS_Q11": 'Saya cenderung memperhatikan detail dan kondisi praktis dari suatu masalah.',
    "FS_Q12": 'Saya menyukai materi yang menunjukkan hubungan langsung dengan aplikasi nyata.',
    "FS_Q13": 'Saya tertarik pada kemungkinan, pola, konsep baru, atau pendekatan yang belum biasa.',
    "FS_Q14": 'Saya menikmati pertanyaan yang menuntut interpretasi dan pemikiran abstrak.',
    "FS_Q15": 'Saya senang menemukan hubungan konseptual yang tidak langsung terlihat.',
    "FS_Q16": 'Saya cukup nyaman dengan gagasan teoritis meskipun belum ada contoh praktisnya.',
    "FS_Q17": 'Diagram, grafik, peta konsep, dan representasi visual membantu saya memahami materi.',
    "FS_Q18": 'Saya lebih cepat mengingat informasi ketika ditampilkan secara visual.',
    "FS_Q19": 'Saya suka melihat hubungan antarkonsep melalui gambar atau skema.',
    "FS_Q20": 'Saya merasa visualisasi membantu mengurangi kerumitan suatu topik.',
    "FS_Q21": 'Penjelasan verbal atau teks tertulis membantu saya memahami materi dengan baik.',
    "FS_Q22": 'Saya suka membaca uraian atau mendengarkan penjelasan rinci tentang suatu konsep.',
    "FS_Q23": 'Saya dapat membangun pemahaman dari penjelasan kata-kata tanpa selalu membutuhkan gambar.',
    "FS_Q24": 'Saya sering mengandalkan catatan tertulis atau penjelasan lisan ketika belajar.',
    "FS_Q25": 'Saya lebih nyaman belajar ketika materi disusun langkah demi langkah secara berurutan.',
    "FS_Q26": 'Saya biasanya memahami bagian-bagian kecil terlebih dahulu sebelum melihat keseluruhan.',
    "FS_Q27": 'Saya merasa progres belajar lebih mudah diikuti bila urutannya jelas.',
    "FS_Q28": 'Saya suka menyelesaikan satu tahap sebelum beralih ke tahap berikutnya.',
    "FS_Q29": 'Kadang saya baru memahami suatu topik ketika tiba-tiba melihat gambaran besarnya.',
    "FS_Q30": 'Saya dapat melompat antarbagian materi dan kemudian menghubungkannya menjadi satu pemahaman.',
    "FS_Q31": 'Saya sering memerlukan gambaran keseluruhan sebelum detail-detailnya terasa bermakna.',
    "FS_Q32": 'Saya nyaman memahami materi melalui hubungan luas antar topik, meskipun urutannya tidak selalu linear.',
}

SKALA = {1: "Sangat tidak setuju", 2: "Tidak setuju", 3: "Netral", 4: "Setuju", 5: "Sangat setuju"}

PENJELASAN = {
    "Active": "Cenderung memahami materi dengan mencoba langsung, berdiskusi, dan bekerja bersama orang lain.",
    "Reflective": "Cenderung memahami materi dengan memikirkannya lebih dulu secara mendalam sebelum mencoba atau berdiskusi.",
    "Setara": "Skor Active dan Reflective sama besar, sehingga tidak ada kecenderungan yang lebih kuat pada sumbu ini.",
}


@st.cache_resource
def muat_model(nama):
    for jalur in [FOLDER / nama, *FOLDER.glob(f"*/{nama}")]:
        if jalur.exists():
            return joblib.load(jalur)
    st.error(f"File {nama} tidak ditemukan.")
    st.stop()


def isi_jawaban(awalan):
    jawaban = {}
    for kode, teks in PERTANYAAN.items():
        jawaban[kode] = st.select_slider(
            f"{kode[-2:]}. {teks}",
            options=list(SKALA),
            value=3,
            format_func=lambda n: f"{n} ({SKALA[n]})",
            key=f"{awalan}_{kode}",
        )
    return pd.DataFrame([jawaban])[list(PERTANYAAN)]


def tab_klasifikasi():
    st.subheader("Klasifikasi preferensi belajar")
    st.caption("Framework Felder Silverman, sumbu Active Reflective. Jawab 32 pernyataan dengan skala 1 sampai 5.")
    model = muat_model("Model_klasifikasi.joblib")
    X = isi_jawaban("k")

    if st.button("Prediksi kategori", key="k_tombol"):
        label = model.predict(X)[0]
        st.success(f"Kategori prediksi: **{label}** (Felder Silverman, Active Reflective)")
        st.write(PENJELASAN[label])
        st.caption("Hasil ini meniru aturan skoring survei dan bukan diagnosis gaya belajar.")


def tab_regresi():
    st.subheader("Prediksi IPK")
    st.caption("Framework Felder Silverman. Jawab 32 pernyataan dengan skala 1 sampai 5.")
    model = muat_model("Model_regresi.joblib")
    X = isi_jawaban("r")

    if st.button("Prediksi IPK", key="r_tombol"):
        ipk = float(model.predict(X)[0])
        if ipk < 0 or ipk > 4:
            st.warning(f"Prediksi {ipk:.2f} berada di luar rentang IPK 0 sampai 4.")
        else:
            st.success(f"Prediksi IPK: **{ipk:.2f}** (skala 0 sampai 4)")
        st.info(
            "Prediksi ini bukan IPK resmi dan bukan jaminan akademik. "
            "Model memiliki galat rata rata sekitar 0,36 poin dan tidak lebih baik "
            "dari menebak rerata IPK, sehingga hasilnya hanya untuk ilustrasi tugas."
        )


st.set_page_config(page_title="UAS Pembelajaran Mesin", layout="centered")
st.title("Preferensi Belajar dan Prediksi IPK")
st.write("Aplikasi tidak meminta identitas. Jawaban tidak disimpan.")

tab1, tab2 = st.tabs(["Klasifikasi", "Regresi"])
with tab1:
    tab_klasifikasi()
with tab2:
    tab_regresi()
