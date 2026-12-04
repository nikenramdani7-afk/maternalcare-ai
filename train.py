from pathlib import Path
import io, zipfile, urllib.request, json
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
BASE=Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
URL='https://archive.ics.uci.edu/static/public/863/maternal+health+risk.zip'
FEATURES=['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate']
LABELS=['low risk','mid risk','high risk']
def train():
    raw=BASE/'dataset_asli.csv'
    if not raw.exists():
        with urllib.request.urlopen(URL,timeout=60) as response:
            with zipfile.ZipFile(io.BytesIO(response.read())) as z:
                name=next(n for n in z.namelist() if n.lower().endswith('.csv'))
                raw.write_bytes(z.read(name))
    df=pd.read_csv(raw); df.columns=df.columns.str.strip()
    n_raw=len(df)
    df=df[FEATURES+['RiskLevel']].copy()
    for c in FEATURES: df[c]=pd.to_numeric(df[c],errors='coerce')
    df['RiskLevel']=df['RiskLevel'].astype('string').str.strip().str.lower()
    df=df.dropna(); df=df[df.RiskLevel.isin(LABELS)]
    n_valid=len(df)
    # Avoid identical inputs appearing in both training and test sets.
    conflict=df.groupby(FEATURES)['RiskLevel'].transform('nunique').gt(1)
    n_conflict=int(conflict.sum()); df=df.loc[~conflict].drop_duplicates(subset=FEATURES)
    df.to_csv(BASE/'dataset_bersih.csv',index=False)
    Xtr,Xte,ytr,yte=train_test_split(df[FEATURES],df.RiskLevel,test_size=.2,random_state=42,stratify=df.RiskLevel)
    model=RandomForestClassifier(n_estimators=200,random_state=42,class_weight='balanced',n_jobs=-1)
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    metrics={'raw_rows':n_raw,'valid_rows':n_valid,'conflicting_rows_removed':n_conflict,'duplicate_rows_removed':n_valid-n_conflict-len(df),'clean_rows':len(df),'train_rows':len(Xtr),'test_rows':len(Xte),'accuracy':accuracy_score(yte,pred),'report':classification_report(yte,pred,labels=LABELS,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(yte,pred,labels=LABELS).tolist(),'labels':LABELS}
    joblib.dump(model,BASE/'model.joblib'); (BASE/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2)); return metrics
if __name__=='__main__': train()
