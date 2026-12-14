# Klasifikasi Soal Sistem Basis Data

Aplikasi web untuk mengelompokkan dan memberi tag soal Sistem Basis Data berbahasa Indonesia ke dalam enam level kognitif Taksonomi Bloom. Aplikasi menggunakan model fine tunned IndoBERT [`shfaly/indobert-blooms-rdbms`](https://huggingface.co/shfaly/indobert-blooms-rdbms).

## Identitas Tim

| Nama | NPM |
|---|---|
| Shofy Aliya | 140810230063 |
| Hanna Evelyn Gultom | 140810230066 |
| Bunga Adlyna Windasari | 140810230068 |
| Maritza Ratnamaya N. | 140810230076 |

## Gunakan aplikasi

Buka versi online di [auto-tagger-blooms-rdbms.streamlit.app](https://auto-tagger-blooms-rdbms.streamlit.app/), atau jalankan aplikasi secara lokal mengikuti petunjuk di bawah.

## Menjalankan secara lokal

Dari PowerShell pada root folder proyek:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Streamlit akan membuka browser secara otomatis. Jika tidak, buka [http://localhost:8501](http://localhost:8501). Biarkan terminal tetap berjalan selama aplikasi digunakan. Hentikan dengan `Ctrl+C`.

Saat pertama kali model dimuat, aplikasi mengunduh model dari Hugging Face dan menyimpannya di cache lokal. Koneksi internet diperlukan untuk unduhan pertama.

## Memasukkan soal

- Ketik atau tempel soal dengan satu soal pada setiap baris.
- Unggah file TXT ber-encoding UTF-8 dengan satu soal per baris.
- Unggah CSV ber-encoding UTF-8 dengan kolom `teks_soal`, `soal`, `question`, `questions`, atau `pertanyaan`.
- Maksimal 500 soal dan ukuran file 5 MB per proses.
- Unduh hasil klasifikasi sebagai CSV.

Aplikasi ini ditujukan khusus untuk soal Sistem Basis Data. Hasil klasifikasi merupakan saran otomatis dan perlu ditinjau kembali.

Saat menggunakan versi online, soal dikirim ke server aplikasi untuk diproses. Saat menggunakan versi lokal, pemrosesan berlangsung di komputer Anda.