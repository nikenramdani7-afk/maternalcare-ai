from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import altair as alt

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='MaternalCare AI', page_icon='🌷', layout='wide')
FEATURES = ['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate']
LABELS = ['Usia (tahun)','Tekanan sistolik (mmHg)','Tekanan diastolik (mmHg)','Gula darah (mmol/L)','Suhu tubuh (°C)','Detak jantung (bpm)']
NAMES = {'low risk':'Rendah','mid risk':'Sedang','high risk':'Tinggi'}
ORDER = ['Rendah','Sedang','Tinggi']
COLORS = ['#39896e','#c58a35','#c45b79']
SOURCE = 'https://doi.org/10.24432/C5DP5D'
st.markdown('''<style>
.stApp {background:#fff8fa;color:#293d38;}
[data-testid="stSidebar"] {background:#eaf3ef;}
[data-testid="stSidebar"] * {color:#254b40;}
[data-testid="stHeader"] {background:rgba(255,248,250,.85);}
.block-container {padding-top:2.4rem;max-width:1250px;}
h1,h2,h3 {color:#254b40 !important;}
.hero {background:linear-gradient(115deg,#f4dce5,#e0f0e7);border:1px solid #e5d9df;border-radius:24px;padding:32px;margin-bottom:20px;color:#254b40;}
.hero h1 {font-size:clamp(28px,4vw,45px);margin:8px 0;}
.hero p {font-size:16px;max-width:650px;line-height:1.7;}
.eyebrow {font-size:12px;font-weight:700;letter-spacing:2px;text-transform:uppercase;}
[data-testid="stMetric"] {background:white;border:1px solid #e5dfdf;border-radius:16px;padding:18px;box-shadow:0 4px 16px #243c3010;}
[data-testid="stMetric"] * {color:#254b40 !important;}
[data-testid="stForm"] {background:#ffffff;border:1px solid #e7dce2;border-radius:20px;padding:22px;}
.stButton button,.stFormSubmitButton button {background:#276e5b;color:white;border:0;border-radius:10px;min-height:44px;}
.stButton button:hover,.stFormSubmitButton button:hover {background:#205747;color:white;}
.result {border-radius:18px;padding:24px;margin:18px 0;}
.result h2 {margin:4px 0;}
[data-testid="stNumberInput"] label {color:#293d38;}
</style>''',unsafe_allow_html=True)

@st.cache_data
def read_data():
    return pd.read_csv(BASE/'dataset_bersih.csv')
@st.cache_data
def read_metrics():
    return json.loads((BASE/'metrics.json').read_text(encoding='utf-8'))
@st.cache_resource
def read_model():
    return joblib.load(BASE/'model.joblib')

def hero(kicker,title,description):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{description}</p></div>',unsafe_allow_html=True)

def risk_chart(data, field, title, scores=False):
    axis = alt.Axis(format='.0%') if scores else alt.Axis(format='d')
    chart = alt.Chart(data).mark_bar(cornerRadiusEnd=7).encode(
        x=alt.X('Kategori:N',sort=ORDER,title=None),
        y=alt.Y(f'{field}:Q',title=title,axis=axis,scale=alt.Scale(domain=[0,1]) if scores else alt.Scale(zero=True)),
        color=alt.Color('Kategori:N',scale=alt.Scale(domain=ORDER,range=COLORS),legend=None),
        tooltip=['Kategori',alt.Tooltip(f'{field}:Q',format='.1%' if scores else 'd')]
    ).properties(height=280).configure_view(stroke=None)
    st.altair_chart(chart,use_container_width=True)

with st.sidebar:
    st.markdown('## 🌷 MaternalCare AI')
    st.caption('MATERNAL HEALTH · MACHINE LEARNING')
    st.divider()
    page=st.radio('Navigasi',['🏠 Beranda','📊 Dataset','🩺 Simulasi prediksi','📈 Metode dan evaluasi'])
    st.divider()
    st.markdown('**Kelompok 4**')
    st.caption('Kecerdasan Buatan untuk Kesehatan')
    st.markdown(f'[Sumber dataset UCI]({SOURCE})')
    st.caption('Prototipe akademik • Random Forest')

try:
    df=read_data(); m=read_metrics()
except (FileNotFoundError,ValueError) as e:
    st.error('File dataset_bersih.csv atau metrics.json belum tersedia atau tidak valid. Periksa repository GitHub.')
    st.stop()
st.warning('Prototipe akademik, bukan alat diagnosis atau pengganti tenaga kesehatan. Gunakan data contoh, bukan data pasien yang dapat dikenali.')

if page=='🏠 Beranda':
    hero('🌷  Kesehatan ibu · Kecerdasan buatan','MaternalCare AI','Eksplorasi pola risiko kesehatan ibu melalui enam indikator kesehatan dan algoritma Random Forest. Dikembangkan untuk pembelajaran dan demonstrasi akademik.')
    a,b,c,d=st.columns(4)
    a.metric('Data asli',f"{m['raw_rows']:,}".replace(',','.'))
    b.metric('Data bersih',m['clean_rows'])
    c.metric('Akurasi data uji',f"{m['accuracy']:.2%}")
    d.metric('Kategori model',len(m['labels']))
    st.subheader('Ringkasan dataset')
    left,right=st.columns([3,2])
    with left:
        counts=df.RiskLevel.map(NAMES).value_counts().reindex(ORDER,fill_value=0).rename_axis('Kategori').reset_index(name='Jumlah')
        risk_chart(counts,'Jumlah','Jumlah data bersih')
    with right:
        st.markdown('### Tentang proyek')
        st.write('Model mempelajari pola dari dataset Maternal Health Risk, UCI Machine Learning Repository. Gunakan navigasi di sebelah kiri untuk melihat data, mencoba simulasi, dan memahami evaluasi.')
        st.markdown('**Alur kerja:** UCI → Pembersihan data → Random Forest → Streamlit')
    st.info('Akurasi merupakan hasil pengujian internal pada dataset yang dibersihkan, bukan bukti kelayakan klinis.')
elif page=='📊 Dataset':
    hero('01 · Eksplorasi data','Maternal Health Risk','Kenali sumber, variabel dan distribusi data yang digunakan untuk pelatihan model.')
    st.markdown(f'[Ahmed (2020) — UCI Machine Learning Repository]({SOURCE})')
    st.write('Data dari fasilitas kesehatan di pedesaan Bangladesh. Lisensi CC BY 4.0.')
    a,b,c=st.columns(3)
    a.metric('Data asli',m['raw_rows']); b.metric('Data bersih',len(df)); c.metric('Variabel input',len(FEATURES))
    st.subheader('Distribusi kategori risiko')
    counts=df.RiskLevel.map(NAMES).value_counts().reindex(ORDER,fill_value=0).rename_axis('Kategori').reset_index(name='Jumlah')
    risk_chart(counts,'Jumlah','Jumlah data bersih')
    st.subheader('Kamus variabel')
    st.dataframe(pd.DataFrame({'Variabel':FEATURES+['RiskLevel'],'Keterangan':[l if f != 'BodyTemp' else 'Suhu tubuh (°C pada tampilan; °F pada data sumber)' for f,l in zip(FEATURES,LABELS)]+['Kategori keluaran']}),hide_index=True,use_container_width=True)
    st.subheader('Pratinjau dataset bersih')
    display_df = df.copy()
    display_df['BodyTemp'] = ((display_df['BodyTemp'] - 32) * 5 / 9).round(2)
    st.dataframe(display_df.head(30).rename(columns={'BodyTemp':'BodyTemp (°C)'}),hide_index=True,use_container_width=True)
    st.caption('Suhu ditampilkan dalam Celsius. File dataset asli dan unduhan tetap menggunakan Fahrenheit.')
    st.download_button('Unduh dataset bersih (CSV)',df.to_csv(index=False),'dataset_bersih.csv','text/csv')
elif page=='🩺 Simulasi prediksi':
    hero('02 · Simulasi akademik','Simulasi klasifikasi','Masukkan enam indikator menggunakan data contoh untuk mendemonstrasikan cara kerja model.')
    if not (BASE/'model.joblib').exists():
        st.error('Model belum tersedia di GitHub.'); st.stop()
    model=read_model()
    with st.form('input'):
        cols=st.columns(2); vals={}
        for i,(f,l) in enumerate(zip(FEATURES,LABELS)):
            if f == 'BodyTemp':
                c = cols[i%2].number_input(l, value=round((float(df[f].median())-32)*5/9, 2), step=0.1, format='%.2f')
                vals[f] = round(c*9/5+32, 1)
            else:
                vals[f]=cols[i%2].number_input(l,value=float(df[f].median()),step=0.1 if f == 'BS' else 1.0)
        st.caption('Suhu Celsius dikonversi otomatis ke Fahrenheit untuk model yang sudah dilatih.')
        submit=st.form_submit_button('Jalankan simulasi',use_container_width=True)
    if submit:
        if any(not df[f].min()<=vals[f]<=df[f].max() for f in FEATURES) or vals['SystolicBP']<vals['DiastolicBP']:
            st.error('Input di luar rentang dataset bersih atau tekanan darah tidak konsisten.'); st.stop()
        x=pd.DataFrame([vals],columns=FEATURES)
        pred=model.predict(x)[0]; name=NAMES[pred]
        bg={'Rendah':'#e0f2e9','Sedang':'#fff1d6','Tinggi':'#f9dce5'}[name]
        st.markdown(f'<div class="result" style="background:{bg};color:#254b40"><div class="eyebrow">Kategori keluaran model</div><h2>{name}</h2><p>Hasil simulasi klasifikasi akademik.</p></div>',unsafe_allow_html=True)
        scores=pd.DataFrame({'Kategori':[NAMES[k] for k in model.classes_],'Skor':model.predict_proba(x)[0]})
        risk_chart(scores,'Skor','Skor model',True)
        st.caption('Skor model bukan probabilitas klinis tervalidasi. Kategori rendah tidak menjamin kesehatan atau keamanan.')
else:
    hero('03 · Evaluasi model','Performa Random Forest','Hasil pengujian internal, proses pengolahan data dan keterbatasan model.')
    a,b,c=st.columns(3)
    a.metric('Akurasi data uji',f"{m['accuracy']:.2%}"); b.metric('Data latih',m['train_rows']); c.metric('Data uji',m['test_rows'])
    st.subheader('Persiapan data')
    a,b,c=st.columns(3)
    a.metric('Label bertentangan dihapus',m['conflicting_rows_removed']); b.metric('Duplikat dihapus',m['duplicate_rows_removed']); c.metric('Data bersih',m['clean_rows'])
    st.write('Input identik dengan label bertentangan dikeluarkan, duplikat input dihapus, lalu data dibagi secara stratified 80:20. Random Forest menggabungkan 200 pohon keputusan.')
    st.subheader('Evaluasi setiap kategori')
    report=pd.DataFrame(m['report']).T
    st.dataframe(report,use_container_width=True)
    rows=[]
    for k in m['labels']:
        for metric in ['precision','recall','f1-score']:
            rows.append({'Kategori':NAMES[k],'Metrik':metric,'Skor':m['report'][k][metric]})
    chart=alt.Chart(pd.DataFrame(rows)).mark_bar(cornerRadiusEnd=4).encode(x=alt.X('Kategori:N',sort=ORDER,title=None),xOffset='Metrik:N',y=alt.Y('Skor:Q',scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format='.0%')),color=alt.Color('Metrik:N',scale=alt.Scale(range=['#39896e','#c45b79','#c58a35'])),tooltip=['Kategori','Metrik',alt.Tooltip('Skor:Q',format='.1%')]).properties(height=300).configure_view(stroke=None)
    st.altair_chart(chart,use_container_width=True)
    st.subheader('Confusion matrix')
    matrix=pd.DataFrame(m['confusion_matrix'],index=[NAMES[k] for k in m['labels']],columns=[NAMES[k] for k in m['labels']])
    matrix.index.name='Aktual'; matrix.columns.name='Prediksi'
    st.caption('Baris = kategori aktual; kolom = kategori prediksi.')
    st.dataframe(matrix,use_container_width=True)
    st.subheader('Keterbatasan')
    st.write('Data berasal dari Bangladesh, variabel terbatas, identitas pasien tidak tersedia untuk pemisahan pasien secara pasti, dan model belum divalidasi secara klinis di Indonesia. Pembersihan data juga mengurangi jumlah sampel dan dapat mengubah distribusi kategori.')
    st.info(f"Recall risiko sedang: {m['report']['mid risk']['recall']:.2%}. Model masih memiliki keterbatasan dalam mengenali kategori tersebut.")
st.divider()
st.caption('MaternalCare AI · Kelompok 4 · Prototipe akademik | Dataset: Ahmed (2020), UCI Machine Learning Repository, CC BY 4.0.')
