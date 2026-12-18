## 1. Import Library dan Memuat Data
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, PowerTransformer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.feature_selection import mutual_info_classif


pd.set_option('display.max_columns', None)
sns.set_style('whitegrid')
RANDOM_STATE = 42

# Upload file Pumpkin_Seeds_Dataset.xlsx ke Colab
from google.colab import files
uploaded = files.upload()

df = pd.read_excel('Pumpkin_Seeds_Dataset.xlsx', sheet_name='Pumpkin_Seeds_Dataset')

print('Jumlah observasi:', df.shape[0])
print('Jumlah variabel :', df.shape[1])
print()

print(df['Class'].value_counts())
print()
print(df['Class'].value_counts(normalize=True).round(3))

## 2. Penelaahan Data
display(df.head())
print('Ukuran data  :', df.shape)

df.info()

df.dtypes

num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = df.select_dtypes(exclude="number").columns.tolist()
print("Variabel numerik  (%d):" % len(num_cols), num_cols)
print("Variabel kategorik (%d):" % len(cat_cols), cat_cols)

df.describe().T

df.describe(include="object")

# Variabel kategorik turunan: kelompok ukuran biji berdasarkan tertil Major_Axis_Length sebagai pengganti Area
df["Ukuran_Biji"] = pd.qcut(df["Major_Axis_Length"], q=3, labels=["Kecil", "Sedang", "Besar"])

#Bar Chart
df["Class"].value_counts().plot(kind="bar", color="lavender", edgecolor="black")
plt.xlabel("Jenis Biji (Class)")
plt.ylabel("Frekuensi")
plt.title("Distribusi Jenis Biji Labu")
plt.xticks(rotation=0)
plt.show()

df["Ukuran_Biji"].value_counts().plot(kind="bar", color="lavender", edgecolor="black")
plt.xlabel("Ukuran Biji")
plt.ylabel("Frekuensi")
plt.title("Distribusi Ukuran Biji Labu")
plt.xticks(rotation=0)
plt.show()

print(df["Class"].value_counts(), "\n")
print(df["Ukuran_Biji"].value_counts())

#Scatter Plot menggunakan variabel yang tersedia di dataset
df.plot.scatter(x="Equiv_Diameter", y="Major_Axis_Length", figsize=(10, 6), alpha=0.4, s=20)
plt.xlabel("Equiv Diameter")
plt.ylabel("Major Axis Length")
plt.title("Hubungan Equiv Diameter dan Major Axis Length")
plt.show()

df.plot.scatter(x="Eccentricity", y="Compactness", figsize=(10, 6), alpha=0.4, s=20)
plt.xlabel("Eccentricity")
plt.ylabel("Compactness")
plt.title("Hubungan Eccentricity dan Compactness")
plt.show()

#Matriks Korelasi Pearson (seluruh variabel numerik)
# Filter secara dinamis hanya kolom yang bertipe numerik asli (mengabaikan kolom kategori seperti Ukuran_Biji)
kolom_numerik_aktual = df.select_dtypes(include=["number"]).columns
corr = df[kolom_numerik_aktual].corr(method="pearson")
print(corr.round(3))

#Visualisasi Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(
    corr,
    annot=True,
    cmap="RdBu",
    fmt=".2f",
    vmin=-1, vmax=1,
    cbar_kws={'label': 'Koefisien Korelasi'},
    linewidths=0
)

plt.title("Matriks Korelasi Variabel Numerik")
plt.tight_layout()
plt.show()

#Boxplot menggunakan variabel yang ada di dataset
classes = df["Class"].unique().tolist()
colors = ["snow", "grey"]

for var in ["Major_Axis_Length", "Eccentricity"]:
    data = [df[df["Class"] == c][var] for c in classes]
    plt.figure(figsize=(10, 6))
    box = plt.boxplot(data, patch_artist=True, tick_labels=classes)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
    plt.xlabel("Jenis Biji (Class)")
    plt.ylabel(var)
    plt.title(f"{var} berdasarkan Jenis Biji")
    plt.show()

# Ringkasan per kelompok dan jumlah nilai ekstrem (aturan 1,5 x IQR)
print(df.groupby("Class")[["Major_Axis_Length", "Eccentricity"]].agg(["median", "mean", "std"]).round(3))
for v in ["Major_Axis_Length", "Eccentricity"]:
    for c, g in df.groupby("Class")[v]:
        q1, q3 = g.quantile([0.25, 0.75]); iqr = q3 - q1
        n = ((g < q1 - 1.5*iqr) | (g > q3 + 1.5*iqr)).sum()
        print(f"{v:18s} | {c:14s} | IQR = {iqr:10.3f} | outlier = {n}")

## 3. Validasi Data
#Informasi dataset
print(f"Jumlah Baris: {df.shape[0]}, Jumlah Kolom: {df.shape[1]}\n")
print(df.dtypes)

missing = df.isna().sum().sort_values(ascending=False)
print("Jumlah Missing Value:")
display(missing)

duplikat = df.duplicated().sum()
print("Jumlah duplikat:")
print(duplikat)

#mengidentifikasi variabel kategorik
cat_cols = df.select_dtypes(include="object").columns
print("Variabel kategorik:")
print(cat_cols)
#mengecek konsistensi kategori
for col in cat_cols:
  print(f"\nVariabel: {col}")
  print(df[col].value_counts(dropna=False))

num_cols = ['Major_Axis_Length', 'Minor_Axis_Length', 'Equiv_Diameter',
            'Eccentricity', 'Solidity', 'Extent', 'Compactness']
print(df[num_cols].describe().T[['min', 'mean', 'max', 'std']])

# Cek aturan logika/fisik dataset
invalid_axis = df[df['Major_Axis_Length'] < df['Minor_Axis_Length']]
invalid_ratio = df[(df[['Eccentricity', 'Solidity', 'Extent', 'Compactness']] < 0).any(axis=1) |
                   (df[['Eccentricity', 'Solidity', 'Extent', 'Compactness']] > 1).any(axis=1)]
invalid_non_positive = df[(df[['Major_Axis_Length', 'Minor_Axis_Length', 'Equiv_Diameter']] <= 0).any(axis=1)]

print(f"\nAnomali Major < Minor Axis: {len(invalid_axis)} baris")
print(f"Anomali Rasio di luar [0, 1]: {len(invalid_ratio)} baris")
print(f"Anomali Dimensi <= 0: {len(invalid_non_positive)} baris")

## 4. Pembersihan Data
df.info()
print("\nStatistik deskriptif:")
display(df.describe().T)

print("\nMissing value per kolom:")
print(df.isna().sum())

print("\nJumlah baris duplikat:", df.duplicated().sum())

print("\nDistribusi kelas:")
print(df["Class"].value_counts(dropna=False))
#Variabel numerik yang akan dilakukan imputasi
numeric_cols = [
    "Major_Axis_Length", "Minor_Axis_Length", "Eccentricity",
    "Equiv_Diameter", "Extent", "Solidity","Compactness"
]

#Mengubah tipe data menjadi numerik
for col in numeric_cols:
  df[col] = pd.to_numeric(df[col], errors="coerce")

#Imputasi missing value menggunakan median
for col in numeric_cols:
  df[col] = df[col].fillna(df[col].median())
from pandas.core.arrays import categorical
#Variabel kategorik yang akan dilakukan imputasi
categorical_cols = ["Class"]

#Imputasi missing calue variabel kategorik menggunakan modus
for col in categorical_cols:
  df[col] = df[col].fillna(df[col].mode()[0])
#Mengecek kembali jumlah missing value setelah prosess cleaning
missing_after = df.isna().sum().sort_values(ascending=False)
print("Jumlah missing value setelah cleaning:")
display(missing_after[missing_after > 0])

## 5. Penentuan Objek Data
#Penentuan Sampel/Observasi
FITUR_AWAL = ['Major_Axis_Length', 'Minor_Axis_Length', 'Equiv_Diameter',
              'Eccentricity', 'Solidity', 'Extent', 'Compactness']
label_map = {'Çerçevelik': 0, 'Ürgüp Sivrisi': 1}   # 1 = kelas positif

kriteria = (df['Class'].isin(label_map)
            & df[FITUR_AWAL].notna().all(axis=1)
            & (df[FITUR_AWAL] > 0).all(axis=1))
df_sample = df.loc[kriteria].copy()

print('Observasi sebelum seleksi:', len(df))
print('Observasi sesudah seleksi:', len(df_sample))
print('Observasi dikeluarkan    :', len(df) - len(df_sample))

#Variabel Prediktor dan Variabel yang Dikeluarkan
dikeluarkan_awal = {
    'Class'        : 'Variabel target',
    'Class_encoded': 'Hasil encoding target (data leakage)',
    'Target'       : 'Hasil encoding target (data leakage)',
    'Ukuran_Biji'  : 'Turunan Major_Axis_Length untuk eksplorasi saja (redundan)',
}
X = df_sample[FITUR_AWAL].copy()
y = df_sample['Class'].map(label_map).astype(int)

assert not set(dikeluarkan_awal) & set(X.columns)
print('Kandidat fitur:', list(X.columns))
print('Dataset ini tidak memiliki kolom identitas (ID/nomor urut).')

#Pembagian Data Latih dan Data Uji (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
print('Data latih:', X_train.shape, '| Data uji:', X_test.shape)
print('Proporsi kelas latih:', y_train.value_counts(normalize=True).round(3).to_dict())
print('Proporsi kelas uji  :', y_test.value_counts(normalize=True).round(3).to_dict())

#Korelasi
AMBANG = 0.80

# Korelasi fitur dengan target (data latih)
corr_target = X_train.corrwith(y_train)
print('Korelasi fitur dengan target:')
print(corr_target.sort_values(key=abs, ascending=False).round(3).to_string())

# Heatmap SEBELUM penghapusan
plt.figure(figsize=(8, 6))
sns.heatmap(X_train.corr(), annot=True, fmt='.2f', cmap='RdBu', vmin=-1, vmax=1)
plt.title('Matriks Korelasi Antarfitur - Sebelum Penghapusan (Data Latih)')
plt.tight_layout(); plt.show()

# Hapus fitur redundan secara iteratif sampai tidak ada |r| >= AMBANG ---
redundan = {}
sisa = list(X_train.columns)

while True:
    c = X_train[sisa].corr().abs()
    atas = c.where(np.triu(np.ones(c.shape, dtype=bool), k=1)).stack()
    atas = atas[atas >= AMBANG]
    if atas.empty:
        break
    f1, f2 = atas.idxmax()
    r = atas.max()
    # buang fitur yang korelasinya dengan target lebih lemah
    buang, simpan = (f1, f2) if abs(corr_target[f1]) < abs(corr_target[f2]) else (f2, f1)
    redundan[buang] = (f'Redundan dengan {simpan} (|r| = {r:.3f}) '
                       f'dan korelasinya dengan target lebih lemah')
    sisa.remove(buang)
    print(f'{f1} vs {f2}: |r| = {r:.3f} -> keluarkan {buang}')

# Heatmap SESUDAH penghapusan + verifikasi
corr_sisa = X_train[sisa].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr_sisa, annot=True, fmt='.2f', cmap='RdBu', vmin=-1, vmax=1)
plt.title('Matriks Korelasi Antarfitur - Sesudah Penghapusan (Data Latih)')
plt.tight_layout(); plt.show()

maks = corr_sisa.abs().where(np.triu(np.ones(corr_sisa.shape, dtype=bool), k=1)).max().max()
print(f'\nFitur tersisa : {sisa}')
print(f'|r| maksimum antarfitur tersisa: {maks:.3f}')
assert maks < AMBANG, 'Masih ada pasangan fitur dengan |r| >= 0,80'

#Feature Importance (Random Forest)
kandidat = [f for f in FITUR_AWAL if f not in redundan]

rf_seleksi = RandomForestClassifier(random_state=RANDOM_STATE)
rf_seleksi.fit(X_train[kandidat], y_train)
importance = pd.Series(rf_seleksi.feature_importances_, index=kandidat).sort_values(ascending=False)
print(importance.round(3).to_string())

sns.barplot(x=importance.values, y=importance.index, color='steelblue')
plt.title('Feature Importance Random Forest'); plt.xlabel('Importance')
plt.tight_layout(); plt.show()

#SHAP Score
import shap

nilai = shap.TreeExplainer(rf_seleksi).shap_values(X_train[kandidat])
# format keluaran SHAP berbeda antarversi; ambil nilai untuk kelas positif
if isinstance(nilai, list):
    nilai = nilai[1]
elif nilai.ndim == 3:
    nilai = nilai[:, :, 1]

shap_score = pd.Series(np.abs(nilai).mean(axis=0), index=kandidat).sort_values(ascending=False)
print(shap_score.round(4).to_string())
shap.summary_plot(nilai, X_train[kandidat])

#Wrapper Method (RFE)
from sklearn.feature_selection import RFE

rfe = RFE(RandomForestClassifier(random_state=RANDOM_STATE), n_features_to_select=5)
rfe.fit(X_train[kandidat], y_train)
print('Fitur terpilih RFE:', [f for f, s in zip(kandidat, rfe.support_) if s])

#Fitur Terpilih
fitur_terpilih = importance.head(5).index.tolist()

ringkasan = [(f, 'Digunakan',
              f'Importance {importance[f]:.3f}; r dengan target {corr_target[f]:.3f}')
             for f in fitur_terpilih]
ringkasan += [(f, 'Dikeluarkan', alasan) for f, alasan in redundan.items()]
ringkasan += [(f, 'Dikeluarkan', f'Importance terendah ({importance[f]:.3f})')
              for f in kandidat if f not in fitur_terpilih]
ringkasan += [(f, 'Dikeluarkan', a) for f, a in dikeluarkan_awal.items()
              if f in df.columns or f == 'Class']
pd.set_option('display.max_colwidth', None)
display(pd.DataFrame(ringkasan, columns=['Variabel', 'Status', 'Alasan']))

X_train_sel = X_train[fitur_terpilih].copy()
X_test_sel  = X_test[fitur_terpilih].copy()

## 6. Mengonstruksi Data
#Encoding
print(X_train_sel.dtypes)
print('Fitur kategorik:', X_train_sel.select_dtypes(exclude='number').colu
print('Kode target :', label_map)
      
#Pembentukan Fitur Baru
def buat_fitur(data):
    out = pd.DataFrame(index=data.index)
    out['Aspect_Ratio'] = data['Major_Axis_Length'] / data['Minor_Axis_Length']
    out['Axis_Product'] = data['Major_Axis_Length'] * data['Minor_Axis_Length']
    out['Ellipse_Fill'] = data['Equiv_Diameter']**2 / (data['Major_Axis_Length'] * data['Minor_Axis_Length'])
    return out

fitur_baru = buat_fitur(X_train)   # dievaluasi pada data latih saja
evaluasi = []
for f in fitur_baru.columns:
    r_target = fitur_baru[f].corr(y_train)
    r_fitur = X_train_sel.corrwith(fitur_baru[f]).abs()
    layak = abs(r_target) >= 0.10 and r_fitur.max() < AMBANG
    evaluasi.append([f, round(r_target, 3), r_fitur.idxmax(), round(r_fitur.max(), 3),
                     'Digunakan' if layak else 'Tidak digunakan'])

display(pd.DataFrame(evaluasi, columns=['Fitur_Baru', 'r_target', 'Paling_mirip',
                                        'r_dengan_fitur', 'Keputusan']))

#Pembagian Data Latih dan Data Uji (80:20)
# Dibagi di 5.3 (test_size=0.20, random_state=42, stratify=y)
# sebelum seleksi fitur, untuk mencegah data leakage
print('Data latih:', X_train_sel.shape)
print('Data uji  :', X_test_sel.shape)
display(pd.DataFrame({'Latih': y_train.value_counts(normalize=True),
                      'Uji': y_test.value_counts(normalize=True)}).round(3))

#Transformasi Fitur Miring (Yeo-Johnson)
from sklearn.preprocessing import PowerTransformer

print(X_train_sel.skew().round(3))
miring = X_train_sel.columns[X_train_sel.skew().abs() > 1].tolist()

X_train_tr, X_test_tr = X_train_sel.copy(), X_test_sel.copy()
pt = PowerTransformer(method='yeo-johnson', standardize=False)
X_train_tr[miring] = pt.fit_transform(X_train_sel[miring])   # fit: data latih
X_test_tr[miring]  = pt.transform(X_test_sel[miring])        # transform: data uji

print('Fitur ditransformasi:', miring)
print('Skewness sesudah:', X_train_tr[miring].skew().round(3).to_dict())

#Standarisasi
scaler = StandardScaler()
X_train_std = pd.DataFrame(scaler.fit_transform(X_train_tr),
                           columns=fitur_terpilih, index=X_train_tr.index)
X_test_std  = pd.DataFrame(scaler.transform(X_test_tr),
                           columns=fitur_terpilih, index=X_test_tr.index)
display(X_train_std.agg(['mean', 'std']).T.round(4))

## 7. Penentuan Label Data
# Memeriksa distribusi kelas awal dan memastikan tidak ada nilai yang hilang (missing values)
print("Distribusi kelas awal pada variabel target:")
print(df['Class'].value_counts(dropna=False))
print("\nJumlah nilai target yang hilang (NaN):", df['Class'].isnull().sum())
# Menetapkan nama kelas sesuai dataset (contoh: Çerçevelik sebagai negatif, Ürgüp Sivrisi sebagai positif)
kelas_negatif_nama = 'Çerçevelik'
kelas_positif_nama = 'Ürgüp Sivrisi'

# Melakukan pengkodean label (Label Encoding) ke bentuk numerik 0 dan 1
label_mapping = {
    kelas_negatif_nama: 0,
    kelas_positif_nama: 1
}

df['target_encoded'] = df['Class'].map(label_mapping)
# Memeriksa konsistensi label setelah pengkodean
print("\nDistribusi kelas setelah pengkodean (0 dan 1):")
print(df['target_encoded'].value_counts())
print("Jumlah nilai NaN setelah pengkodean:", df['target_encoded'].isnull().sum())
# Memisahkan Fitur (X) dan Target (y)
y = df['target_encoded']
X = df[fitur_terpilih]
print(y.head())
print(X.head())

## 8. Pemodelan Data
# Melakukan encoding pada label target kelas
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Membagi data menjadi Data Latih (Train) dan Data Uji (Test) yang sama untuk kedua model
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Melakukan Standardisasi Fitur agar skala data seragam
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Jumlah data latih : {X_train.shape[0]} baris")
print(f"Jumlah data uji   : {X_test.shape[0]} baris")

# Membangun dan Melatih Kedua Model Klasifikasi
# Model 1: Logistic Regression
log_reg = LogisticRegression(random_state=RANDOM_STATE)
log_reg.fit(X_train_scaled, y_train)
# Menampilkan Hasil Prediksi
y_pred_logreg = log_reg.predict(X_test_scaled)

# Model 2: Random Forest Classifier
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_features='sqrt',
    bootstrap=True,
    random_state=42
)
rf_model.fit(X_train_scaled, y_train)
# Menampilkan Hasil Prediksi
y_pred_rf = rf_model.predict(X_test_scaled)

# Mengembalikan nilai prediksi numerik ke label kelas aslinya
y_pred_logreg_labels = le.inverse_transform(y_pred_logreg)
y_pred_rf_labels = le.inverse_transform(y_pred_rf)
y_test_labels = le.inverse_transform(y_test)

# Membuat DataFrame perbandingan 10 data uji pertama
comparison_df = pd.DataFrame({
    'Kelas Aktual': y_test_labels[:10],
    'Prediksi (Logistic Regression)': y_pred_logreg_labels[:10],
    'Prediksi (Random Forest)': y_pred_rf_labels[:10]
})

print("Perbandingan Hasil Prediksi pada 10 Data Uji Pertama:")
display(comparison_df)

from sklearn.tree import plot_tree
# Visualisasi Salah Satu Pohon Keputusan (Decision Tree) di dalam Random Forest
# Karena Random Forest terdiri dari banyak pohon (n_estimators=100)
plt.figure(figsize=(20, 10))
plot_tree(
    rf_model.estimators_[0], # Mengambil pohon pertama dari 100 pohon
    feature_names=X.columns,
    class_names=['Kelas 0', 'Kelas 1'],
    filled=True,
    rounded=True,
    max_depth=3 # Dibatasi kedalamannya agar gambar tetap terbaca jelas
)
plt.title("Visualisasi Struktur Salah Satu Pohon Keputusan di dalam Random Forest", fontsize=16)
plt.show()

#Hyperparameter Tuning
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

# Tentukan ruang pencarian (grid) parameter untuk membatasi kompleksitas pohon
param_grid = {
    'n_estimators': [50, 100, 200],             # Jumlah pohon
    'max_depth': [10, 20],           # Membatasi kedalaman maksimum pohon (mencegah overfitting)
    'min_samples_split': [5, 10],      # Jumlah minimum sampel untuk memecah node
    'min_samples_leaf': [2, 4],        #Jumlah minimum sampel yang harus ada pada leaf node
    'max_features': ['sqrt', 'log2', 0.5]           # Batasi jumlah fitur per split
}

# Inisialisasi base model Random Forest
rf = RandomForestClassifier(random_state=42, class_weight='balanced')

# Gunakan StratifiedKFold agar proporsi kelas seimbang di setiap fold
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring_metrics = {
    'accuracy': 'accuracy',
    'precision': 'precision',
    'recall': 'recall',
    'f1': 'f1'
}
# Inisialisasi RandomizedSearchCV (lebih cepat dari GridSearchCV untuk ruang parameter besar)
random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=20,          
    cv=cv_strategy,
    scoring=scoring_metrics, # Sesuaikan dengan metrik evaluasi
    refit='accuracy',
    random_state=42,
    n_jobs=-1,          
    verbose=1
)

# Lakukan proses fitting tuning pada data latih
print("Menjalankan Hyperparameter Tuning...")
random_search.fit(X_train_scaled, y_train)

# Ambil model terbaik hasil tuning
best_rf_model = random_search.best_estimator_

print("Kombinasi Hyperparameter Terbaik:")
print(random_search.best_params_)
print(f"Skor Terbaik Berdasarkan Metrik Acuan: {random_search.best_score_:.4f}")

# Mengubah hasil cv_results_ menjadi tabel agar mudah dilihat
results_df = pd.DataFrame(random_search.cv_results_)

# Menampilkan kolom skor rata-rata untuk masing-masing metrik
kolom_metrik = [
    'mean_test_accuracy',
    'mean_test_precision',
    'mean_test_recall',
    'mean_test_f1'
]

print("Skor rata-rata untuk setiap metrik pada kombinasi terbaik:")
print(results_df.loc[random_search.best_index_, kolom_metrik])

## 9. Evaluasi Pemodelan
# Definisikan Fungsi Evaluasi
def metrics(y_true, y_pred):
    return {"Accuracy":  accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, pos_label=1),
            "Recall":    recall_score(y_true, y_pred, pos_label=1),
            "F1-score":  f1_score(y_true, y_pred, pos_label=1)}

models = {
    "Logistic Regression": log_reg,
    "Random Forest": rf_model,
    "Random Forest Tuning": best_rf_model
}

# Lakukan prediksi secara dinamis
pred_train = {}
pred_test = {}
for name, model in models.items():
    pred_train[name] = model.predict(X_train_scaled)
    pred_test[name] = model.predict(X_test_scaled)

rows = []
for name in models:
    for split, yt, yp in [("Latih", y_train, pred_train[name]), ("Uji", y_test, pred_test[name])]:
        rows.append({"Model": name, "Data": split, **metrics(yt, yp)})
res = pd.DataFrame(rows)

# Tabel perbandingan
table = res.pivot(index="Model", columns="Data", values=["Accuracy", "Precision", "Recall", "F1-score"])
table = table.swaplevel(axis=1).sort_index(axis=1, level=0)[["Latih", "Uji"]]
display(res.round(4))

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

fig, axes = plt.subplots(1, 3, figsize=(11, 4.5))
cm_store = {}
for ax, name in zip(axes, models):
    cm = confusion_matrix(y_test, pred_test[name], labels=[0, 1])
    cm_store[name] = cm
    ConfusionMatrixDisplay(cm, display_labels=["Çerçevelik (0)", "Ürgüp Sivrisi (1)"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name} (data uji)"); ax.grid(False)
plt.tight_layout(); plt.show()

rows = []
for name, cm in cm_store.items():
    tn, fp, fn, tp = cm.ravel()
    rows.append({"Model": name, "TP": tp, "TN": tn, "FP": fp, "FN": fn, "Total": tp+tn+fp+fn})
cm_table = pd.DataFrame(rows).set_index("Model")
display(cm_table)

for name in models:
    r = cm_table.loc[name]
    print(f"{name}: TP={r.TP}, TN={r.TN}, FP={r.FP}, FN={r.FN}")
    print(f"    {r.TP} dari {r.TP+r.FN} biji Ürgüp Sivrisi terdeteksi benar; {r.FN} terlewat (menjadi Çerçevelik).")
    print(f"    {r.TN} dari {r.TN+r.FP} biji Çerçevelik terdeteksi benar; {r.FP} salah dikira Ürgüp Sivrisi.")

cmp = res.copy()
cmp_wide = cmp.pivot(index="Model", columns="Data")[["Accuracy", "Precision", "Recall", "F1-score"]]
display(cmp_wide.round(4))

# Visualisasi
plot_df = res.melt(id_vars=["Model", "Data"], var_name="Metrik", value_name="Nilai")
g = sns.catplot(data=plot_df, x="Metrik", y="Nilai", hue="Model", col="Data", kind="bar", height=4.2, aspect=1.25, palette=["steelblue","grey","lavender"])
g.set(ylim=(0.75, 1.0))
for ax in g.axes.ravel():
    for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=8)
g.fig.suptitle("Perbandingan Kinerja Model (kelas positif = Ürgüp Sivrisi)", y=1.04)
plt.show()

gap = (res[res.Data == "Latih"].set_index("Model")[["Accuracy","Precision","Recall","F1-score"]]
       - res[res.Data == "Uji"].set_index("Model")[["Accuracy","Precision","Recall","F1-score"]])
gap.columns = [f"Selisih {c}" for c in gap.columns]
display(gap.round(4))
