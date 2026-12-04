import streamlit as st
import pandas as pd
import joblib, json
from pathlib import Path
BASE=Path(__file__).resolve().parent
st.set_page_config(page_title='MaternalCare AI',page_icon='🌿',layout='wide')
st.title('MaternalCare AI')
st.caption('Kelompok 4 | Klasifikasi risiko kesehatan ibu')
st.warning('Prototipe akademik, bukan alat diagnosis atau pengganti tenaga kesehatan. Gunakan data contoh, bukan data pasien yang dapat dikenali.')
page=st.sidebar.radio('Navigasi',['Beranda','Dataset','Simulasi prediksi','Metode dan evaluasi'])
source='https://doi.org/10.24432/C5DP5D'
if page=='Beranda':
    st.header('Mengenal proyek')
    st.write('Aplikasi ini mempelajari hubungan enam variabel kesehatan dengan kategori risiko pada dataset UCI menggunakan Random Forest. Hasil merupakan klasifikasi pola data, bukan penilaian klinis.')
    st.write('Pilih menu Dataset untuk memahami data, Simulasi prediksi untuk mencoba model, atau Metode dan evaluasi untuk melihat hasil pengujian.')
elif page=='Dataset':
    st.header('Maternal Health Risk — UCI')
    st.markdown(f'[Sumber resmi: Ahmed (2020)]({source})')
    st.write('Data dikumpulkan dari fasilitas kesehatan di pedesaan Bangladesh. Lisensi CC BY 4.0.')
    st.table(pd.DataFrame({'Variabel':['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate','RiskLevel'],'Arti':['Usia (tahun)','Tekanan sistolik (mmHg)','Tekanan diastolik (mmHg)','Gula darah (mmol/L)','Suhu (°F)','Detak jantung (bpm)','Kategori risiko']}))
    if (BASE/'dataset_bersih.csv').exists():
        df=pd.read_csv(BASE/'dataset_bersih.csv'); st.metric('Baris data setelah pembersihan',len(df)); st.dataframe(df.head(15)); st.bar_chart(df.RiskLevel.value_counts())
    else: st.info('Jalankan train.py terlebih dahulu untuk melihat data.')
elif page=='Simulasi prediksi':
    st.header('Simulasi dengan data contoh')
    if not (BASE/'model.joblib').exists(): st.error('Model belum tersedia. Jalankan notebook pelatihan terlebih dahulu.'); st.stop()
    model=joblib.load(BASE/'model.joblib')
    df=pd.read_csv(BASE/'dataset_bersih.csv')
    features=['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate']
    labels=['Usia (tahun)','Tekanan sistolik (mmHg)','Tekanan diastolik (mmHg)','Gula darah (mmol/L)','Suhu tubuh (°F)','Detak jantung (bpm)']
    with st.form('input'):
        cols=st.columns(2); vals={}
        for i,(f,l) in enumerate(zip(features,labels)):
            vals[f]=cols[i%2].number_input(l,value=float(df[f].median()),step=1.0 if f not in ['BS','BodyTemp'] else 0.1)
        submit=st.form_submit_button('Jalankan simulasi')
    if submit:
        if any(not df[f].min()<=vals[f]<=df[f].max() for f in features) or vals['SystolicBP']<vals['DiastolicBP']:
            st.error('Input berada di luar rentang data pelatihan atau tekanan darah tidak konsisten.'); st.stop()
        x=pd.DataFrame([vals],columns=features); pred=model.predict(x)[0]
        st.subheader('Kategori keluaran model: '+{'low risk':'Rendah','mid risk':'Sedang','high risk':'Tinggi'}.get(pred,pred))
        st.bar_chart(pd.Series(model.predict_proba(x)[0],index=model.classes_,name='Skor model'))
        st.caption('Skor model bukan probabilitas klinis yang tervalidasi. Kategori rendah tidak menjamin kesehatan atau keamanan.')
else:
    st.header('Metode dan evaluasi')
    st.write('Random Forest menggabungkan banyak pohon keputusan. Data dibersihkan, input identik dengan label bertentangan dikeluarkan, duplikat input dihapus, lalu dibagi secara stratified 80% pelatihan dan 20% pengujian.')
    if (BASE/'metrics.json').exists():
        m=json.loads((BASE/'metrics.json').read_text()); st.metric('Akurasi data uji',f"{m['accuracy']:.2%}"); st.write('Data latih:',m['train_rows'],'| Data uji:',m['test_rows']); st.dataframe(pd.DataFrame(m['report']).T); st.write('Confusion matrix (baris aktual, kolom prediksi)'); st.dataframe(pd.DataFrame(m['confusion_matrix'],index=m['labels'],columns=m['labels']))
    else: st.info('Hasil evaluasi muncul setelah pelatihan.')
    st.write('Keterbatasan: data berasal dari Bangladesh, variabel terbatas, identitas pasien tidak tersedia untuk memisahkan pasien secara pasti, dan model belum divalidasi secara klinis di Indonesia.')
