import streamlit as st
import pandas as pd
import geopandas as gpd
import folium
from streamlit_folium import st_folium
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# =====================================================================
# 1. SETUP TAMPILAN DASHBOARD (FULL WIDTH)
# =====================================================================
st.set_page_config(
    page_title="Sistem Rekomendasi Lokasi UMKM Kuliner Baru Berbasis Random Forest", 
    layout="wide"
)

st.title("🍔 Sistem Rekomendasi Lokasi UMKM Kuliner Baru Berbasis Random Forest")
st.markdown("---")

# =====================================================================
# 2. LOAD ARTIFACTS MODEL & SPASIAL WITH CACHING
# =====================================================================
@st.cache_resource
def load_ml_artifacts():
    model = joblib.load('random_forest_umkm_model.pkl')
    encoder = joblib.load('label_encoder_umkm.pkl')
    return model, encoder

@st.cache_data
def load_spatial_data():
    gdf = gpd.read_file("Dataset_Spasial_Prediksi_RF.shp")
    if 'kecamata' in gdf.columns:
        gdf = gdf.drop_duplicates(subset=['kecamata'], keep='first')
    elif 'kecamatan' in gdf.columns:
        gdf = gdf.drop_duplicates(subset=['kecamatan'], keep='first')
        
    if gdf.crs and gdf.crs.to_string() != "EPSG:4326":
        gdf = gdf.to_crs(epsg=4326)
    return gdf

@st.cache_data
def load_point_layers():
    try:
        gdf_pasar = gpd.read_file("Pasar_Modern_Tradisional.shp")
        if gdf_pasar.crs and gdf_pasar.crs.to_string() != "EPSG:4326":
            gdf_pasar = gdf_pasar.to_crs(epsg=4326)
    except:
        gdf_pasar = None

    try:
        gdf_kampus = gpd.read_file("Kampus_Merged.shp")
        if gdf_kampus.crs and gdf_kampus.crs.to_string() != "EPSG:4326":
            gdf_kampus = gdf_kampus.to_crs(epsg=4326)
    except:
        gdf_kampus = None
        
    return gdf_pasar, gdf_kampus

# Validasi Loading Data & Model
try:
    rf_model, encoder = load_ml_artifacts()
    gdf = load_spatial_data()
    gdf_pasar, gdf_kampus = load_point_layers()
except Exception as e:
    st.error(f"❌ Gagal memuat komponen sistem! Detail: {e}")
    st.stop()

nama_kolom_kec = 'kecamata' if 'kecamata' in gdf.columns else 'kecamatan'

# =====================================================================
# BAGIAN A: SPATIAL FEATURE ENGINEERING (QGIS)
# =====================================================================
st.header("🗺️ Bagian A: Spatial Feature Engineering (QGIS)")
st.markdown("""
Proses ini berfokus pada ekstraksi dan transformasi data spasial mentah menggunakan **QGIS** untuk menghasilkan variabel-variabel penentu (*Features*) komersial. 
Tahapan *Feature Engineering* Spasial yang dilakukan meliputi:
* **Buffer & Count:** Menghitung jumlah fasilitas pasar tradisional/modern dalam radius **2 KM** (`Jml_Pasar2`).
* **Proximity Analysis:** Menghitung jumlah area institusi pendidikan (kampus) dalam radius **1 KM** (`Jml_Kampus`).
* **Spatial Join:** Mengintegrasikan data indeks daya beli masyarakat (`Daya_Beli`) serta kepadatan UMKM eksisting (`Kpd_UMKM`) ke dalam basis data spasial poligon kecamatan Surabaya.
""")
st.markdown("---")

# =====================================================================
# BAGIAN B: IMPLEMENTASI RANDOM FOREST & ANALISIS KLASIFIKASI
# =====================================================================
st.header("⚙️ Bagian B: Implementasi Random Forest & Analisis Klasifikasi")

col_analisis_kiri, col_analisis_kanan = st.columns(2)

with col_analisis_kiri:
    st.subheader("📊 Hasil Evaluasi Performa Model Klasifikasi")
    st.metric("Akurasi Evaluasi Model (Accuracy Score)", "90.00 %")
    
    st.text("Laporan Klasifikasi Lengkap (Classification Report):")
    report_data = {
        "Rendah": {"precision": 0.88, "recall": 1.00, "f1-score": 0.93, "support": 7},
        "Tinggi": {"precision": 1.00, "recall": 0.67, "f1-score": 0.80, "support": 3},
        "accuracy": 0.90,
        "macro avg": {"precision": 0.94, "recall": 0.83, "f1-score": 0.87, "support": 10},
        "weighted avg": {"precision": 0.91, "recall": 0.90, "f1-score": 0.89, "support": 10}
    }
    st.json(report_data)
    
    st.markdown("### 🧠 Analisis Konseptual: Mengapa Random Forest Lebih Baik dari Naive Bayes?")
    st.markdown("""
    1. **Pelanggaran Asumsi Independensi (Multikolinearitas):** Algoritma *Naive Bayes* bekerja dengan asumsi mutlak bahwa seluruh fitur bersifat independen. Namun pada realitas data ekonomi-spasial, tingkat **`Kpd_UMKM`** (Kepadatan UMKM) berbanding lurus dan terikat erat dengan tingginya **`Daya_Beli`** serta **`Jml_Pasar2`** di suatu kecamatan. *Naive Bayes* akan menghitung probabilitas variabel yang terikat ini secara berulang (*double-counting*), membuat prediksi menjadi bias. Sebaliknya, *Random Forest* menangani korelasi antar-fitur secara elegan melalui teknik *feature bagging* saat membangun percabangan pohon.
    2. **Stabilitas dan Imbalansi Data Kecil:** Dengan basis data 31 kecamatan di Surabaya, algoritma *ensemble* berbasis sekumpulan *Decision Trees* pada *Random Forest* jauh lebih andal dalam mereduksi varians error serta mencegah *overfitting* dibandingkan pendekatan probabilitas bersyarat sederhana milik *Naive Bayes*.
    """)

with col_analisis_kanan:
    st.subheader("📈 Feature Importance (Bobot Pengaruh Variabel)")
    st.markdown("Grafik kontribusi masing-masing fitur spasial riil hasil kalkulasi dari model pohon *Random Forest*:")
    
    importances = rf_model.feature_importances_
    fitur_names = ['Jml_Pasar2', 'Jml_Kampus', 'Kpd_UMKM', 'Daya_Beli']
    
    feat_importances = pd.DataFrame({'Fitur': fitur_names, 'Importance': importances})
    feat_importances = feat_importances.sort_values(by='Importance', ascending=False)
    
    fig, ax = plt.subplots(figsize=(6, 3.5))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')
    
    sns.barplot(x='Importance', y='Fitur', data=feat_importances, hue='Fitur', palette='viridis', legend=False, ax=ax)
    
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('white')
    ax.spines['bottom'].set_color('white')
    ax.set_xlabel('Score Importance')
    
    for p in ax.patches:
        width = p.get_width()
        ax.text(width + 0.01, p.get_y() + p.get_height()/2, f'{width:.4f}', 
                va='center', ha='left', fontsize=9, color='white', fontweight='bold')
        
    st.pyplot(fig)
    
    st.markdown("### 🔍 Interpretasi & Strategi Bisnis UMKM Berdasarkan Variabel Dominan")
    st.markdown("""
    Berdasarkan kalkulasi model, variabel **`Kpd_UMKM`** (Kepadatan UMKM Eksisting) terbukti menjadi **fitur paling dominan (kontribusi > 60%)** dalam keputusan model untuk menentukan potensi kelayakan wilayah. Hal ini membawa implikasi strategis krusial bagi pelaku UMKM Kuliner baru:
    * **Indikator Validasi Pasar (*Market Validation*):** Tingginya kepadatan UMKM eksisting di suatu area bertindak sebagai bukti nyata bahwa ekosistem ekonomi di wilayah tersebut sudah matang dan memiliki basis massa konsumen kuliner yang aktif.
    * **Strategi Aglomerasi Komersial (*Hotelling's Law*):** Pelaku UMKM kuliner disarankan memanfaatkan efek aglomerasi—yaitu sengaja membuka usaha di klaster atau sentra kuliner yang sudah ramai untuk menangkap limpahan (*spillover*) traffic konsumen.
    """)

st.markdown("---")

# =====================================================================
# BAGIAN C: PEMETAAN MULTI-LAYER & HASIL PREDIKSI LOKASI INTERAKTIF
# =====================================================================
st.header("🗺️ Bagian C: Pemetaan Multi-Layer & Hasil Prediksi Lokasi Interaktif")
st.caption("Gunakan panel kontrol layer di pojok kanan atas peta geospasial untuk mengaktifkan/menyembunyikan layer visualisasi.")

def custom_style(feature):
    pred = feature['properties']['Pred_Poten']
    if pred == 'Tinggi' or pred == 'TINGGI':
        warna = '#21c356'
    elif pred == 'Rendah' or pred == 'RENDAH':
        warna = '#ff4b4b'
    else:
        warna = '#808080'
    return {
        'fillColor': warna,
        'color': 'black',
        'weight': 1.2,
        'fillOpacity': 0.6
    }

tooltip_fields = [nama_kolom_kec, "Pred_Poten"]
for field in ["Jml_Pasar2", "Jml_Kampus", "Daya_Beli", "Kpd_UMKM"]:
    if field in gdf.columns:
        tooltip_fields.append(field)

m = gdf.explore(
    column="Pred_Poten",
    categorical=True,
    style_kwds={'style_function': custom_style},
    tooltip=tooltip_fields,
    popup=True,
    legend=False,
    name="Zonasi Prediksi Klasifikasi Model"
)

# PROSES ITERASI LAYER TITIK PASAR DENGAN MENGAKTIFKAN HOVER TOOLTIP NAMA
if gdf_pasar is not None:
    fg_pasar = folium.FeatureGroup(name="Layer Titik: Pasar Modern & Tradisional")
    for idx, row in gdf_pasar.iterrows():
        if row.geometry and row.geometry.geom_type == 'Point':
            # Pencarian nama kolom string di attribute table (mengakomodasi variasi huruf kapital)
            nama_pasar = "Pasar / Mall"
            for col in ['nama', 'NAMA', 'name', 'NAME', 'Nama']:
                if col in gdf_pasar.columns:
                    nama_pasar = str(row[col])
                    break
                    
            folium.Marker(
                location=[row.geometry.y, row.geometry.x],
                popup=folium.Popup(nama_pasar, parse_html=True),
                tooltip=folium.Tooltip(nama_pasar, sticky=True), # Sticky=True membuat tulisan menempel di kursor saat di-hover
                icon=folium.Icon(color='blue', icon='shopping-cart', prefix='fa')
            ).add_to(fg_pasar)
    fg_pasar.add_to(m)

# PROSES ITERASI LAYER TITIK KAMPUS DENGAN MENGAKTIFKAN HOVER TOOLTIP NAMA
if gdf_kampus is not None:
    fg_kampus = folium.FeatureGroup(name="Layer Titik: Kampus")
    for idx, row in gdf_kampus.iterrows():
        if row.geometry and row.geometry.geom_type == 'Point':
            nama_kampus = "Fasilitas Pendidikan / Kantor"
            for col in ['nama', 'NAMA', 'name', 'NAME', 'Nama']:
                if col in gdf_kampus.columns:
                    nama_kampus = str(row[col])
                    break
                    
            folium.Marker(
                location=[row.geometry.y, row.geometry.x],
                popup=folium.Popup(nama_kampus, parse_html=True),
                tooltip=folium.Tooltip(nama_kampus, sticky=True), # Menampilkan nama instansi saat kursor melintas (hover)
                icon=folium.Icon(color='orange', icon='graduation-cap', prefix='fa')
            ).add_to(fg_kampus)
    fg_kampus.add_to(m)

folium.LayerControl().add_to(m)
st_folium(m, width="100%", height=550)

if gdf_pasar is None and gdf_kampus is None:
    st.info("💡 Catatan: File layer titik tambahan tidak terdeteksi di folder. Peta hanya menampilkan peta poligon dasar.")

st.markdown("---")

# =====================================================================
# 4. TABEL INTEGRASI KLASIFIKASI KECAMATAN DI BAGIAN BAWAH
# =====================================================================
kolom_tabel = [nama_kolom_kec, 'Pred_Poten']
for col in ['Jml_Pasar2', 'Jml_Kampus', 'Daya_Beli', 'Kpd_UMKM']:
    if col in gdf.columns:
        kolom_tabel.append(col)

df_tinggi = gdf[gdf['Pred_Poten'].str.upper() == 'TINGGI'][kolom_tabel].rename(columns={nama_kolom_kec: 'Kecamatan'})
df_rendah = gdf[gdf['Pred_Poten'].str.upper() == 'RENDAH'][kolom_tabel].rename(columns={nama_kolom_kec: 'Kecamatan'})

col_table_kiri, col_table_kanan = st.columns(2)

with col_table_kiri:
    st.markdown("🟢 **Rekomendasi Wilayah: Potensi Tinggi (Kelas Kategori Optimal)**")
    st.dataframe(df_tinggi, width='stretch')

with col_table_kanan:
    st.markdown("🔴 **Peringatan Batasan Wilayah: Potensi Rendah (Kategori Kejenuhan/Minim Traksi)**")
    st.dataframe(df_rendah, width='stretch')
