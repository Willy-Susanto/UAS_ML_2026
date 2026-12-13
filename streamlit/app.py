from pathlib import Path
import math

import joblib
import pandas as pd
import streamlit as st

# File model .joblib dicari di folder models, di folder app.py, atau di subfoldernya.
FOLDER_APLIKASI = Path(__file__).resolve().parent

DAFTAR_MODEL = {
    "Klasifikasi": "Model_klasifikasi.joblib",
    "Regresi": "Model_regresi.joblib",
}

ANGGOTA = [
    ("Willy Susanto", "240712761"),
    ("Roy Malvin", "240712848"),
    ("Vincensius Bijann Gaudi Setiawan", "240712929"),
]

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


st.set_page_config(
    page_title="UAS Pembelajaran Mesin",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-title {font-size: 2.3rem; font-weight: 750; margin-bottom: .2rem;}
    .subtitle {color: #687789; margin-bottom: 1.25rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def cari_file(nama_file: str):
    kandidat = [
        FOLDER_APLIKASI / nama_file,
        FOLDER_APLIKASI.parent / "models" / nama_file,
        *sorted(FOLDER_APLIKASI.glob(f"*/{nama_file}")),
    ]
    for path in kandidat:
        if path.is_file():
            return path
    return None


@st.cache_resource(show_spinner=False)
def muat_model(path_teks: str, waktu_modifikasi: int, ukuran_file: int):
    try:
        model = joblib.load(path_teks)
        if not hasattr(model, "predict"):
            return None, "Isi file bukan model yang mempunyai metode predict()."
        if getattr(model, "n_features_in_", len(PERTANYAAN)) != len(PERTANYAAN):
            return None, f"Model membutuhkan {model.n_features_in_} fitur, sedangkan aplikasi mengirim {len(PERTANYAAN)}."
        return model, None
    except Exception as exc:
        return None, f"Gagal memuat model: {exc}"


def ambil_model(nama_file: str):
    path = cari_file(nama_file)
    if path is None:
        return None, f"File tidak ditemukan: {nama_file}"
    data_file = path.stat()
    return muat_model(str(path), data_file.st_mtime_ns, data_file.st_size)


def isi_jawaban(awalan: str) -> pd.DataFrame:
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


# SIDEBAR
with st.sidebar:
    st.subheader("📁 Status Model")
    for nama, nama_file in DAFTAR_MODEL.items():
        if cari_file(nama_file):
            st.success(f"{nama}: file tersedia", icon="✅")
        else:
            st.warning(f"{nama}: file belum ditemukan", icon="⚠️")

    st.divider()
    st.subheader("ℹ️ Tentang Aplikasi")
    st.caption(
        "Fitur: 32 jawaban Felder Silverman (skala 1 sampai 5). "
        "Klasifikasi memprediksi sumbu Active Reflective, regresi memprediksi IPK. "
        "Aplikasi tidak meminta identitas dan jawaban tidak disimpan."
    )


# HALAMAN UTAMA
st.markdown('<div class="main-title">📚 Preferensi Belajar dan Prediksi IPK</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">UAS Pembelajaran Mesin, framework Felder Silverman</div>', unsafe_allow_html=True)

tab_klasifikasi, tab_regresi = st.tabs(["🧭 Klasifikasi", "🎓 Regresi"])

with tab_klasifikasi:
    st.subheader("Jawab 32 Pernyataan")
    X_klasifikasi = isi_jawaban("k")
    tombol_klasifikasi = st.button("🔍 Prediksi Kategori", type="primary", use_container_width=True, key="k_tombol")

    if tombol_klasifikasi:
        model, pesan_error = ambil_model(DAFTAR_MODEL["Klasifikasi"])
        if pesan_error:
            st.error(pesan_error)
        else:
            try:
                label = str(model.predict(X_klasifikasi)[0])
                st.divider()
                st.subheader("Hasil Prediksi Kategori")
                with st.container(border=True):
                    st.metric("Kategori (sumbu Active Reflective)", label)
                    st.write(PENJELASAN.get(label, ""))
                st.caption("Hasil ini meniru aturan skoring survei dan bukan diagnosis gaya belajar.")
            except Exception as exc:
                st.error(f"Prediksi gagal: {exc}")

with tab_regresi:
    st.subheader("Jawab 32 Pernyataan")
    X_regresi = isi_jawaban("r")
    tombol_regresi = st.button("🔍 Prediksi IPK", type="primary", use_container_width=True, key="r_tombol")

    if tombol_regresi:
        model, pesan_error = ambil_model(DAFTAR_MODEL["Regresi"])
        if pesan_error:
            st.error(pesan_error)
        else:
            try:
                ipk = float(model.predict(X_regresi)[0])
                if not math.isfinite(ipk):
                    raise ValueError("Prediksi IPK bukan angka yang valid.")
                st.divider()
                st.subheader("Hasil Prediksi IPK")
                with st.container(border=True):
                    st.metric("Prediksi IPK (skala 0 sampai 4)", f"{ipk:.2f}")
                if ipk < 0 or ipk > 4:
                    st.warning(f"Prediksi {ipk:.2f} berada di luar rentang IPK 0 sampai 4.")
                st.info(
                    "Prediksi ini bukan IPK resmi dan bukan jaminan akademik. "
                    "Model memiliki galat rata rata sekitar 0,36 poin dan tidak lebih baik "
                    "dari menebak rerata IPK, sehingga hasilnya hanya untuk ilustrasi tugas."
                )
            except Exception as exc:
                st.error(f"Prediksi gagal: {exc}")

st.divider()
st.caption(" | ".join(f"© {nama} / {nim}" for nama, nim in ANGGOTA))
