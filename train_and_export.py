import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# =====================================================================
# TAHAP 1: MEMUAT DATASET & AUTOLABELING (DATA RIIL TETAP UTUH)
# =====================================================================
print("[INFO] Membaca dataset hasil spatial engineering QGIS...")
df = pd.read_csv("Dataset_Final.csv")

# Membuat garis pembatas (threshold) berbasis nilai median kota Surabaya
kpd_median = df['Kpd_UMKM'].median()
daya_beli_median = df['Daya_Beli'].median()

# Menentukan label target klasifikasi (kunci jawaban) tanpa mengubah data asli
df['Target_Potensi'] = np.where(
    (df['Kpd_UMKM'] >= kpd_median) & (df['Daya_Beli'] >= daya_beli_median), 
    'Tinggi', 
    'Rendah'
)

print(f"[INFO] Labeling selesai. Distribusi kelas: \n{df['Target_Potensi'].value_counts()}\n")

# Seleksi fitur spasial numerik riil dan variabel target baru
X = df[['Jml_Pasar2', 'Jml_Kampus', 'Kpd_UMKM', 'Daya_Beli']]
y = df['Target_Potensi']  

# Mengubah kelas string ("Tinggi"/"Rendah") menjadi format biner (0/1)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Pembagian data training dan testing (70:30) dengan stratifikasi seimbang
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

# =====================================================================
# TAHAP 2: PELATIHAN MODEL RANDOM FOREST & EVALUASI
# =====================================================================
print("[INFO] Melatih model Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)

print("\n" + "="*20 + " METRIK EVALUASI MODEL " + "="*20)
print(f"Akurasi Pengujian Model: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("="*65 + "\n")

# Menyimpan berkas model artifacts untuk engine utama Streamlit
joblib.dump(rf_model, 'random_forest_umkm_model.pkl')
joblib.dump(le, 'label_encoder_umkm.pkl')
print("[INFO] Artifacts model berhasil diekspor.")

# =====================================================================
# TAHAP 3: VISUALISASI FEATURE IMPORTANCE
# =====================================================================
print("[INFO] Membuat grafik visualisasi Feature Importance...")
importances = rf_model.feature_importances_
feature_names = X.columns

feat_importances = pd.DataFrame({'Fitur': feature_names, 'Importance': importances})
feat_importances = feat_importances.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(8, 5))
sns.barplot(x='Importance', y='Fitur', data=feat_importances, hue='Fitur', palette='viridis', legend=False)
plt.title('Visualisasi Feature Importance - Model Random Forest', fontsize=14, fontweight='bold')
plt.xlabel('Skor Kontribusi (Importance)', fontsize=12)
plt.ylabel('Fitur Spasial / Ekonomi', fontsize=12)
plt.tight_layout()

plt.savefig('feature_importance_plot.png', dpi=300)
plt.close()
print("[SUKSES] Grafik visualisasi berhasil disimpan sebagai 'feature_importance_plot.png'!")

# =====================================================================
# TAHAP 4: GENERASI LANGSUNG KE FORMAT SHAPEFILE (.SHP) UNTUK QGIS
# =====================================================================
print("[INFO] Melakukan proses prediksi untuk seluruh kecamatan...")
seluruh_prediksi = rf_model.predict(X)
df['Pred_Poten'] = le.inverse_transform(seluruh_prediksi)

print("[INFO] Mengintegrasikan hasil prediksi dengan Geometri Peta Utama...")
peta_surabaya = gpd.read_file("Kota_Surabaya_KECAMATAN.shp")

# SOLUSI: Ikut sertakan semua kolom numerik spasial agar tidak ketinggalan saat di-merge
df_fitur = df[['kode_kec', 'Jml_Pasar2', 'Jml_Kampus', 'Kpd_UMKM', 'Daya_Beli', 'Pred_Poten']]
peta_final = peta_surabaya.merge(df_fitur, on='kode_kec', how='inner')

# Ekspor otomatis ke berkas spasial baru siap pakai
output_shp = "Dataset_Spasial_Prediksi_RF.shp"
peta_final.to_file(output_shp, driver="ESRI Shapefile")

print(f"\n[SUKSES] Berkas spasial baru '{output_shp}' telah sukses dibuat!")