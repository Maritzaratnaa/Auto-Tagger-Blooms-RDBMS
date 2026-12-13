from __future__ import annotations

import csv
import io
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from model_loader import BloomTagger


MODEL_ID = os.getenv("MODEL_ID", "shfaly/indobert-blooms-rdbms")
MAX_QUESTIONS = 500
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

st.set_page_config(page_title="Klasifikasi Soal Sistem Basis Data", page_icon=None, layout="centered")

st.markdown(
    """
    <style>
    .block-container {max-width: 900px; padding-top: 2.2rem; padding-bottom: 3rem;}
    h1, h2, h3 {font-family: Georgia, 'Times New Roman', serif;}
    div[data-testid="stMetric"] {background:#f4f6f3;border:1px solid #e1e7e1;padding:12px 15px;border-radius:5px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Auto Tagger Soal Sistem Basis Data")
st.write(
    "Klasifikasikan soal berbahasa Indonesia tentang basis data relasional, SQL, perancangan skema, "
    "dan pengelolaan data ke dalam enam level kognitif Taksonomi Bloom."
)
st.markdown("**C1 Ingat · C2 Pahami · C3 Terapkan · C4 Analisis · C5 Evaluasi · C6 Cipta**")
st.divider()


@st.cache_resource(show_spinner="Memuat model IndoBERT dari Hugging Face…")
def load_tagger() -> BloomTagger:
    return BloomTagger(MODEL_ID)


def parse_uploaded_file(uploaded_file) -> list[str]:
    raw = uploaded_file.getvalue()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Ukuran file maksimal 5 MB.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("File harus menggunakan encoding UTF-8.") from exc

    if Path(uploaded_file.name).suffix.lower() == ".txt":
        questions = text.splitlines()
    elif Path(uploaded_file.name).suffix.lower() == ".csv":
        rows = list(csv.reader(io.StringIO(text)))
        if not rows:
            raise ValueError("File CSV kosong.")
        headers = [cell.strip().lower() for cell in rows[0]]
        candidates = ("teks_soal", "soal", "question", "questions", "pertanyaan")
        column = next((headers.index(name) for name in candidates if name in headers), None)
        if column is not None:
            questions = [row[column] for row in rows[1:] if len(row) > column]
        elif all(len(row) == 1 for row in rows):
            questions = [row[0] for row in rows]
            if questions and questions[0].strip().lower() in {"text", "value", "content", "teks", "data"}:
                questions = questions[1:]
        else:
            raise ValueError("CSV perlu kolom teks_soal, soal, question, questions, atau pertanyaan.")
    else:
        raise ValueError("Format file yang didukung hanya CSV dan TXT.")

    return [question.strip() for question in questions if question and question.strip()]


st.subheader("Masukkan soal")
input_mode = st.radio("Cara memasukkan soal", ["Ketik soal", "Unggah CSV atau TXT"], horizontal=True, label_visibility="collapsed")
uploaded_file = None
if input_mode == "Ketik soal":
    question_text = st.text_area(
        "Satu soal pada setiap baris",
        height=210,
        placeholder=(
            "Jelaskan perbedaan primary key dan foreign key.\n"
            "Buat query SQL untuk menampilkan mahasiswa yang mengambil lebih dari tiga mata kuliah."
        ),
    )
    questions = [line.strip() for line in question_text.splitlines() if line.strip()]
else:
    uploaded_file = st.file_uploader("Pilih daftar soal", type=["csv", "txt"], help="TXT: satu soal per baris. CSV: gunakan salah satu nama kolom soal yang dijelaskan di bawah.")
    st.caption("CSV dapat memakai kolom teks_soal, soal, question, questions, atau pertanyaan. TXT berisi satu soal per baris.")
    questions = []
    if uploaded_file is not None:
        try:
            questions = parse_uploaded_file(uploaded_file)
            st.caption(f"{len(questions)} soal ditemukan dalam {uploaded_file.name}.")
        except ValueError as exc:
            st.error(str(exc))

st.caption("Masukkan soal Sistem Basis Data saja. Soal di luar topik ini dapat menghasilkan klasifikasi yang kurang tepat.")

if st.button("Analisis soal", type="primary", use_container_width=True):
    if not questions:
        st.error("Masukkan atau unggah setidaknya satu soal.")
    elif len(questions) > MAX_QUESTIONS:
        st.error(f"Maksimal {MAX_QUESTIONS} soal per proses.")
    else:
        try:
            tagger = load_tagger()
            with st.spinner(f"Menganalisis {len(questions)} soal…"):
                predictions = tagger.predict(questions)
            results = pd.DataFrame(
                [
                    {
                        "Soal": question,
                        "Level Bloom": prediction["label"],
                        "Keyakinan model (%)": prediction["confidence"],
                    }
                    for question, prediction in zip(questions, predictions)
                ]
            )
            st.session_state["bloom_results"] = results
        except Exception as exc:
            st.error(f"Model gagal memproses soal: {exc}")

if "bloom_results" in st.session_state:
    results = st.session_state["bloom_results"]
    st.divider()
    st.subheader("Hasil klasifikasi")
    st.caption(f"{len(results)} soal berhasil dikelompokkan")
    st.dataframe(results, use_container_width=True, hide_index=True)
    csv_bytes = results.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Unduh hasil sebagai CSV", csv_bytes, "hasil_klasifikasi_soal.csv", "text/csv")
    st.caption("Hasil klasifikasi merupakan saran otomatis. Tinjau kembali tag sebelum digunakan.")
