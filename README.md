# 🚀 Membangun Proyek Deep Learning Tingkat Mahir
## Multivariate Multi-Horizon Time Series Forecasting: Bitcoin (BTC/USDT) Price Prediction

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20.0-orange.svg?logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.13.2-red.svg?logo=keras&logoColor=white)](https://keras.io/)
[![Status](https://img.shields.io/badge/Evaluation-Passed%20Advanced%20Threshold-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)]()

Repository ini berisi implementasi proyek Deep Learning tingkat mahir (*Advanced Deep Learning*) untuk prediksi deret waktu multivariat dan multi-horizon (*Multivariate Multi-Horizon Time Series Forecasting*) pada harga Bitcoin (BTC/USDT). Seluruh arsitektur dibangun dengan **Custom Layers**, **Model Subclassing**, **Custom Loss & Callbacks**, serta **Custom Training Loop (`tf.GradientTape`)** tanpa menggunakan pelatihan *built-in* `.fit()`.

---

## 📌 Daftar Isi
1. [Ringkasan Proyek (Executive Summary)](#-ringkasan-proyek-executive-summary)
2. [Dataset & Analisis Eksploratif (EDA)](#-dataset--analisis-eksploratif-eda)
3. [Preprocessing & Pipeline Data](#-preprocessing--pipeline-data)
4. [Arsitektur Model Kustom](#-arsitektur-model-kustom)
5. [Pelatihan Kustom (Custom Training Loop)](#-pelatihan-kustom-custom-training-loop)
6. [Hasil Evaluasi & Performa Model](#-hasil-evaluasi--performa-model)
7. [Struktur Direktori & File](#-struktur-direktori--file)
8. [Panduan Instalasi & Penggunaan](#-panduan-instalasi--penggunaan)
9. [Verifikasi Pemuatan Model (.keras)](#-verifikasi-pemuatan-model-keras)
10. [Profil Pengembang](#-profil-pengembang)

---

## 📖 Ringkasan Proyek (Executive Summary)

Prediksi pergerakan aset kripto seperti Bitcoin memiliki tantangan volatilitas yang ekstrim dan dependensi temporal non-linier. Proyek ini memprediksi harga penutupan (*Close Price*) untuk **24 jam ke depan (24-step horizon)** berdasarkan data historis **72 jam terakhir (72-step lookback window)** dengan menggunakan **9 fitur multivariat**.

### 🌟 Poin Kunci Keunggulan:
- **Zero Data Leakage**: Pembagian dataset (*Train-Validation-Test*) dilakukan secara ketat sebelum normalisasi data. `MinMaxScaler` hanya di-*fit* pada data *training*.
- **Custom Layers from Scratch**: Implementasi mandiri `CustomDense`, `CustomMultiHeadAttention`, `CustomDropout`, dan `CustomLayerNorm` berbasis `tf.keras.layers.Layer`.
- **Seq2Seq Architecture with Teacher Forcing**: Mengimplementasikan model *Encoder-Decoder* LSTM dengan mekanisme *Cross-Attention* dan teknik *Teacher Forcing* selama pelatihan.
- **Custom Training Engine**: Loop pelatihan dibangun penuh menggunakan `tf.GradientTape`, dilengkapi *gradient clipping*, *custom loss function* (`WeightedHorizonLoss` dan `CustomMAELoss`), serta *custom callbacks* (`CustomEarlyStopping` & `CustomReduceLROnPlateau`).
- **Pencapaian Metrik**: Model terbaik (**Seq2Seq Functional**) mencatat **MAE Scaled: 0.006118** (setara **MAE: $400.47 USD**), jauh melampaui kriteria kelulusan *advanced* (MAE < 0.015).

---

## 📊 Dataset & Analisis Eksploratif (EDA)

Dataset yang digunakan merupakan data historis transaksi Bitcoin per jam (*hourly frequency*) dari rentang waktu **21 September 2017 hingga 19 Oktober 2023** (total **53.127 baris data bersih**).

### Fitur yang Digunakan:
| No | Nama Fitur | Kategori | Deskripsi |
|---|---|---|---|
| 1 | `Close` | **Target & Fitur** | Harga penutupan Bitcoin dalam USD |
| 2 | `Volume USDT` | Fitur Finansial | Volume transaksi dalam USDT |
| 3 | `RSI` | Indikator Teknikal | *Relative Strength Index* (momentum pasar) |
| 4 | `MACD_Hist` | Indikator Teknikal | Histogram selisih MACD line dan signal line |
| 5 | `ATR` | Indikator Teknikal | *Average True Range* (pengukur volatilitas) |
| 6 | `KAMAO` | Indikator Teknikal | *Kaufman's Adaptive Moving Average Oscillator* |
| 7 | `close_roll_mean_7` | Feature Engineering | *Rolling Mean* harga Close (window 7 jam) |
| 8 | `close_roll_std_7` | Feature Engineering | *Rolling Standard Deviation* harga Close (window 7 jam) |

### Analisis Deret Waktu:
- **Dekomposisi Musiman (STL)**: Menunjukkan tren makro multi-tahun yang kuat dengan pola musiman harian (siklus 24 jam) yang konsisten.
- **Uji ACF & PACF**: *Autocorrelation Function* (ACF) menunjukkan korelasi signifikan hingga lag 48-72 jam, membuktikan bahwa informasi 3 hari sebelumnya sangat relevan. Oleh karena itu, ditetapkan:
  - `WINDOW_SIZE = 72` (input window / lookback = 72 jam / 3 hari)
  - `HORIZON = 24` (prediksi ke depan = 24 jam / 1 hari)

```
Input Data: (Batch, 72, 8)  ===>  [Model Deep Learning]  ===>  Output: (Batch, 24)
```

---

## ⚙️ Preprocessing & Pipeline Data

### 1. Pembagian Dataset (Split Ratio 70% : 15% : 15%)
Untuk menjaga integritas evaluasi dan mencegah kebocoran informasi masa depan ke masa lalu:
- **Train Set**: 37.188 sampel (70.0%) $\rightarrow$ Digunakan untuk pelatihan model & fitting scaler.
- **Validation Set**: 7.969 sampel (15.0%) $\rightarrow$ Digunakan untuk validasi & early stopping.
- **Test Set**: 7.970 sampel (15.0%) $\rightarrow$ Data uji yang tidak pernah dilihat model sama sekali.

### 2. Normalisasi & Pencegahan Data Leakage
```python
# Fitting HANYA pada data training
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_df)
val_scaled   = scaler.transform(val_df)
test_scaled  = scaler.transform(test_df)
```

### 3. Windowed Dataset & `tf.data.Dataset` Pipeline
Data deret waktu diubah menjadi pasangan tensor berurutan dengan *sliding window*:
- `X_train`: `(37093, 72, 8)` | `y_train`: `(37093, 24)`
- `X_val`: `(7874, 72, 8)` | `y_val`: `(7874, 24)`
- `X_test`: `(7875, 72, 8)` | `y_test`: `(7875, 24)`

Pipeline dioptimalkan dengan `cache()`, `shuffle()`, `batch(64)`, dan `prefetch(tf.data.AUTOTUNE)`.

---

## 🏗️ Arsitektur Model Kustom

### 🧩 1. Custom Layers (Dibangun dari Nol)

1. **`CustomDense`**:
   - Implementasi manual transformasi linear $Y = X \cdot W + b$.
   - Inisialisasi bobot Glorot Uniform, inisialisasi bias Zeros, aktivasi fleksibel (e.g., ReLU), serta dukungan `get_config()` untuk serialisasi.

2. **`CustomMultiHeadAttention`**:
   - Menghitung *Scaled Dot-Product Attention*:
     $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$
   - Mendukung multi-head projection ($h=4$), pemisahan tensor, transposisi, dan proyeksi akhir.

3. **`CustomDropout`**:
   - Masking acak saat tahap `training=True` dengan penskalaan balik (*inverted dropout*) $\frac{1}{1-p}$. Passthrough saat tahap inferensi.

4. **`CustomLayerNorm`**:
   - Normalisasi representasi tersembunyi antar fitur:
     $$\hat{x} = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$
   - Menggunakan parameter terpelajari $\gamma$ (*scale*) dan $\beta$ (*offset*).

---

### 🏛️ 2. Tiga Arsitektur Model yang Dikembangkan

```mermaid
graph TD
    subgraph "1. Baseline LSTM (Functional API)"
        A1[Input: 72x8] --> B1[LSTM 128 + Dropout + LayerNorm]
        B1 --> C1[LSTM 64]
        C1 --> D1[Custom Multi-Head Attention]
        C1 & D1 --> E1[Residual Add + LayerNorm]
        E1 --> F1[GlobalAveragePooling1D]
        F1 --> G1[CustomDense 64 ReLU]
        G1 --> H1[CustomDense 24 Output]
    end

    subgraph "2. Seq2Seq LSTM (Functional API - Best Model)"
        A2[Encoder Input: 72x8] --> B2[Encoder LSTM 128 + MHA + LayerNorm]
        B2 --> C2[Encoder LSTM 128 -> State h, c & Sequences]
        D2[Decoder Input: 24x1 Teacher Forcing] --> E2[Decoder LSTM 128 with Initial State h, c]
        C2 & E2 --> F2[Decoder Attention over Encoder Outputs]
        E2 & F2 --> G2[Concat + LayerNorm + Dropout]
        G2 --> H2[CustomDense 1 -> Reshape 24 Output]
    end

    subgraph "3. Seq2Seq Subclassing (keras.Model)"
        A3[Input: Enc & Dec] --> B3[Encoder Class]
        B3 --> C3[Decoder Class with Step Execution]
        C3 --> D3[Output Forecast: 24 Steps]
    end
```

#### Model 1: Baseline LSTM with Attention (`model_baseline_LSTM.keras`)
- Menggunakan arsitektur LSTM 2 tingkat (128 dan 64 unit).
- Dilengkapi *Custom Multi-Head Self-Attention* (4 heads) dan *Residual Connection*.
- Menghasilkan prediksi 24 step secara simultan melalui *dense output projection*.

#### Model 2: Seq2Seq LSTM Functional with Teacher Forcing (`best_model_seq2seq_LSTM.keras`)
- **Encoder**: Mengolah input 72 jam historis dengan LSTM 128 unit, *Self-Attention*, dan *Layer Normalization*, menghasilkan *hidden state* ($h$), *cell state* ($c$), dan *contextual sequences*.
- **Decoder**: Memanfaatkan *Teacher Forcing* selama pelatihan dengan memasukkan nilai target yang digeser 1 langkah ke belakang ($[0, y_0, y_1, \dots, y_{22}]$).
- Dilengkapi *Cross-Attention* antara output decoder dan representasi encoder untuk menghubungkan dependensi waktu panjang.

#### Model 3: Seq2Seq Subclassing (`model_seq2seq_LSTM.keras`)
- Memisahkan modul ke dalam kelas `Encoder(layers.Layer)`, `Decoder(layers.Layer)`, dan `Seq2SeqSubclass(keras.Model)`.
- Mengimplementasikan alur inferensi autoregresif bertahap (*step-by-step rollout*) di mana prediksi langkah $t$ dijadikan input untuk langkah $t+1$.

---

## 🛠️ Pelatihan Kustom (Custom Training Loop)

Pelatihan dilakukan tanpa memanggil fungsi *built-in* `.fit()`, melainkan dikendalikan secara presisi menggunakan **`tf.GradientTape`**:

```python
# Snippet Algoritma Custom Training Loop
for epoch in range(epochs):
    for X_batch, y_batch in train_ds:
        with tf.GradientTape() as tape:
            y_pred = model(inputs, training=True)
            loss   = loss_fn(y_batch, y_pred)
            
        # Perhitungan Gradien Manual & Gradient Clipping
        gradients = tape.gradient(loss, model.trainable_variables)
        clipped_grads = [tf.clip_by_norm(g, 1.0) for g in gradients]
        optimizer.apply_gradients(zip(clipped_grads, model.trainable_variables))
```

### Komponen Pelatihan Kustom:
1. **`CustomMAELoss`**: Menghitung Mean Absolute Error murni berbasis operasi tensor primitif.
2. **`WeightedHorizonLoss`**: Menerapkan pembobotan dinamis bergradien naik pada langkah horizon masa depan (step 1 = $1.0\times$, step 24 = $5.6\times$). Hal ini mencegah akumulasi kesalahan (*error drift*) pada prediksi jangka panjang.
3. **`CustomEarlyStopping`**: Menghentikan pelatihan jika *validation loss* stagnan selama 6 epoch berturut-turut dan mengembalikan bobot terbaik (*best weights restoration*).
4. **`CustomReduceLROnPlateau`**: Mengurangi *learning rate* sebesar 50% ketika penurunan *loss* validasi melambat.

---

## 📈 Hasil Evaluasi & Performa Model

Evaluasi akhir dilakukan pada **7.875 sekuens data uji (*Test Set*)** yang belum pernah dilihat model selama pelatihan.

### 🏆 Tabel Ringkasan Evaluasi

| Model Arsitektur | MAE (Scaled) | MAE (USD) | Status Ambang Batas (< 0.015) | Catatan Performa |
|---|:---:|:---:|:---:|---|
| **Seq2Seq Functional** | **0.006118** | **$400.47** | ✅ **PASS (Sangat Baik)** | **Best Model** (Terakurat pada horizon 24-jam) |
| **Seq2Seq Subclassing** | **0.006739** | **$441.12** | ✅ **PASS (Sangat Baik)** | Model modular dengan performa tinggi |
| **LSTM Baseline (MHA)** | **0.010019** | **$655.87** | ✅ **PASS (Baik)** | Baseline kuat dengan multi-head attention |

> **Analisis Kriteria**: Seluruh model berhasil menembus ambang batas kelulusan *Advanced* ($\text{MAE} < 0.015$). Model **Seq2Seq Functional** mencatatkan eror terendah, yaitu hanya **0.006118**, yang menunjukkan kemampuan arsitektur Encoder-Decoder dalam memitigasi *drift* prediksi harga kripto.

---

## 📁 Struktur Direktori & File

```text
Membangun-Proyek-Deep-Learning-Tingkat-Mahir/
│
├── .gitignore                                                  # Konfigurasi ignore file Git
├── README.md                                                   # Dokumentasi lengkap proyek
├── requirements.txt                                            # Daftar dependensi & versi library
│
└── DLTM_Nama-siswa/                                            # Paket Submission & Model Artifacts
    ├── Muhammad_Rahman_Shiddiq_Submission_Akhir_DLTM (2).ipynb # Jupyter Notebook utama
    ├── best_model_seq2seq_LSTM.keras                           # Model Seq2Seq Functional terbaik (1.37 MB)
    ├── model_seq2seq_LSTM.keras                                # Model Seq2Seq Subclassing (1.35 MB)
    ├── model_baseline_LSTM.keras                               # Model LSTM Baseline (605 KB)
    └── requirements.txt                                        # Salinan requirements
```

---

## 💻 Panduan Instalasi & Penggunaan

### 1. Kloning Repositori
```bash
git clone https://github.com/rahmanS1d1q/Membangun-Proyek-Deep-Learning-Tingkat-Mahir.git
cd Membangun-Proyek-Deep-Learning-Tingkat-Mahir
```

### 2. Buat & Aktifkan Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / MacOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

---

## 🔄 Verifikasi Pemuatan Model (.keras)

Karena model menggunakan *Custom Layers*, gunakan `keras.utils.custom_object_scope` saat memuat kembali model:

```python
import keras
from tensorflow.keras import layers

# Daftarkan seluruh custom object
CUSTOM_OBJECTS = {
    'CustomDense'              : CustomDense,
    'CustomMultiHeadAttention' : CustomMultiHeadAttention,
    'CustomDropout'            : CustomDropout,
    'CustomLayerNorm'          : CustomLayerNorm,
    'Encoder'                  : Encoder,
    'Decoder'                  : Decoder,
    'Seq2SeqSubclass'          : Seq2SeqSubclass,
}

# Memuat model terbaik
with keras.utils.custom_object_scope(CUSTOM_OBJECTS):
    model = keras.models.load_model('DLTM_Nama-siswa/best_model_seq2seq_LSTM.keras')
    print("✅ Model berhasil dimuat!")
    model.summary()
```

---

## 👤 Profil Pengembang

- **Nama**: Muhammad Rahman Shiddiq
- **GitHub**: [@rahmanS1d1q](https://github.com/rahmanS1d1q)
- **Topik Proyek**: Membangun Proyek Deep Learning Tingkat Mahir (Dicoding / Advanced Deep Learning Track)

---
*Dibuat dengan dedikasi untuk pengembangan solusi Deep Learning mutakhir pada domain deret waktu finansial.*
