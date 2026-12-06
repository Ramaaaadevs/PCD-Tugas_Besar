# Otomatisasi Penggantian Latar Belakang Pas Foto Formal pada Mahasiswa ITERA Menggunakan Segmentasi Warna HSV/LAB dan Deteksi Tepi Sobel

Tugas Besar Pengolahan Citra Digital (IF25-40410) - Semester Ganjil 2026/2027  
Program Studi Teknik Informatika, Institut Teknologi Sumatera  
Kelompok: **Cihuy (RA-08)** | Kelas: **RA** | Topik: **10**

- Aplikasi Demo Live (Streamlit): https://cihuy-tubes-pcd.streamlit.app

## Anggota Kelompok

| No | NIM | Nama | Peran |
| --- | --- | --- | --- |
| 1 | 123140116 | Diwan Ramadhani Dwi Putra | Project Lead |
| 2 | 121140135 | Dimas Azi Rajab Aizar | Data Engineer & Annotator |
| 3 | 123140123 | M. Hafizurrahman Akbar | Computer Vision Engineer |
| 4 | 123140135 | M. Gymnastiar Syahputra | Evaluation & QA Analyst |
| 5 | 123140141 | Jordy Anugrah Akbar | Application Engineer |

## Struktur Repositori

```text
.
├── app.py                              # Aplikasi demo interaktif berbasis Streamlit
├── requirements.txt                    # Daftar pustaka Python
├── Tubes_PCD_Pipeline_Lengkap.ipynb    # Notebook utama pipeline, tuning, evaluasi, dan ablasi
├── laporan/
│   └── Laporan Akhir Tubes PCD.docx    # Dokumen laporan akhir tugas besar
├── Dataset/
│   ├── raw/                            # 50 citra pasfoto mahasiswa (1.jpg - 50.jpg)
│   └── masks/                          # 50 ground truth binary mask manual (1.png - 50.png)
├── output_baseline/                    # Hasil keluaran dan metrik skenario Baseline
├── output_ablasi_1/                    # Hasil keluaran dan metrik skenario Ablasi 1
├── output_ablasi_2/                    # Hasil keluaran dan metrik skenario Ablasi 2
├── output_proposed/                    # Hasil keluaran dan metrik skenario Metode Usulan
└── output_komparasi/                   # Grafik perbandingan, rekap CSV, dan visualisasi kasus uji
```

## Cara Menjalankan Aplikasi Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

