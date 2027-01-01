from pathlib import Path
import json, io, zipfile, urllib.request, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix, silhouette_score
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.calibration import CalibratedClassifierCV
import joblib

SEED = 42
plt.style.use("seaborn-v0_8-whitegrid")

def download_member(url, filename, local=None):
    """Read a user-supplied file/ZIP or download the official dataset."""
    if local:
        payload = Path(local).read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
    if zipfile.is_zipfile(io.BytesIO(payload)):
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            matches = [n for n in archive.namelist() if n.rsplit("/",1)[-1].lower() == filename.lower()]
            if len(matches) != 1:
                raise ValueError(f"Expected one {filename}; found {matches}. Download the dataset manually.")
            return io.BytesIO(archive.read(matches[0]))
    return io.BytesIO(payload)

def audit(df, out):
    report = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(), "unique": df.nunique()})
    report.to_csv(out / "data_quality.csv")
    print(f"Rows: {len(df):,}; columns: {df.shape[1]}; exact duplicate rows: {df.duplicated().sum():,}")
    print(report.to_string())
    return report

def save_plot(out, name):
    plt.tight_layout()
    plt.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close()

def save_json(out, name, obj):
    (out / name).write_text(json.dumps(obj, indent=2, default=lambda x: x.item() if hasattr(x,"item") else str(x)), encoding="utf-8")

def metrics_reg(y, p):
    return {"mae": float(mean_absolute_error(y,p)), "rmse": float(np.sqrt(mean_squared_error(y,p))), "r2": float(r2_score(y,p))}

def bootstrap_mae(y, p, n=500):
    rng=np.random.default_rng(SEED)
    errors=np.abs(np.asarray(y)-np.asarray(p))
    return np.quantile([rng.choice(errors,len(errors),replace=True).mean() for _ in range(n)],[.025,.975]).tolist()

URL="https://archive.ics.uci.edu/static/public/352/online+retail.zip"
def load_data(local=None):
    return pd.read_excel(download_member(URL,"Online Retail.xlsx",local),engine="openpyxl")

def clean_transactions(df):
    x=df.copy()
    x["InvoiceDate"]=pd.to_datetime(x["InvoiceDate"],errors="coerce")
    x["Quantity"]=pd.to_numeric(x["Quantity"],errors="coerce")
    x["UnitPrice"]=pd.to_numeric(x["UnitPrice"],errors="coerce")
    keep=x["CustomerID"].notna() & x["InvoiceDate"].notna() & x["InvoiceNo"].notna() & (x["Quantity"]>0) & (x["UnitPrice"]>0) & ~x["InvoiceNo"].astype(str).str.startswith("C")
    result=x.loc[keep].copy()
    result["CustomerID"]=result["CustomerID"].astype(int).astype(str)
    result["gross_sales"]=result["Quantity"]*result["UnitPrice"]
    return result

def build_rfm(hist,cutoff):
    return hist.groupby("CustomerID").agg(
      recency=("InvoiceDate",lambda s:(cutoff-s.max()).total_seconds()/86400),
      frequency=("InvoiceNo","nunique"),
      monetary=("gross_sales","sum"))

def fit_segments(rfm):
    X=np.log1p(rfm[["recency","frequency","monetary"]])
    scaler=StandardScaler().fit(X); z=scaler.transform(X)
    rows=[]; models={}
    for k in range(2,7):
        model=KMeans(n_clusters=k,n_init=10,random_state=SEED).fit(z)
        models[k]=model
        rows.append({"k":k,"silhouette":silhouette_score(z,model.labels_,sample_size=min(2500,len(z)),random_state=SEED)})
    scores=pd.DataFrame(rows).sort_values("silhouette",ascending=False)
    selected=int(scores.iloc[0]["k"])
    return scores,models[selected],scaler

def run(out,local=None):
    df=load_data(local); audit(df,out); cleaned=clean_transactions(df)
    end=cleaned.InvoiceDate.max(); cutoff=end-pd.Timedelta(days=60)
    hist=cleaned[cleaned.InvoiceDate<cutoff]; future=cleaned[cleaned.InvoiceDate>=cutoff]
    rfm=build_rfm(hist,cutoff); scores,model,scaler=fit_segments(rfm)
    scores.to_csv(out/"cluster_selection.csv",index=False)
    rfm["segment"]=model.labels_
    later=future.groupby("CustomerID").agg(future_orders=("InvoiceNo","nunique"),future_gross_sales=("gross_sales","sum"))
    rfm=rfm.join(later).fillna({"future_orders":0,"future_gross_sales":0})
    rfm["future_buyer"]=(rfm.future_orders>0).astype(int)
    profiles=rfm.groupby("segment").agg(customers=("recency","size"),median_recency_days=("recency","median"),median_orders=("frequency","median"),median_gross_sales=("monetary","median"),future_buyer_rate=("future_buyer","mean"),mean_future_gross_sales=("future_gross_sales","mean"))
    profiles.to_csv(out/"segment_profiles.csv")
    rfm.to_csv(out/"customer_segments.csv")
    monthly=cleaned.set_index("InvoiceDate").gross_sales.resample("MS").sum()
    monthly.to_csv(out/"monthly_gross_sales.csv")
    plt.figure(figsize=(8,4)); monthly.plot(color="#267a97"); plt.ylabel("Gross purchase value (GBP)"); save_plot(out,"sales_trend.png")
    plt.figure(figsize=(7,4)); profiles.future_buyer_rate.plot.bar(color="#267a97"); plt.ylabel("Share buying in next 60 days"); save_plot(out,"future_purchase_by_segment.png")
    results={"raw_rows":len(df),"retained_rows":len(cleaned),"excluded_rows":len(df)-len(cleaned),"historical_customers":len(rfm),"cutoff":str(cutoff),"selected_k":int(scores.iloc[0].k),"silhouette":float(scores.iloc[0].silhouette)}
    save_json(out,"metrics.json",results); joblib.dump({"scaler":scaler,"kmeans":model},out/"model.joblib",compress=3)
    print(profiles.to_string()); print(json.dumps(results,indent=2)); return results

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Run the real-data analytical workflow")
    parser.add_argument("--data",default=None,help="Optional local dataset file or ZIP")
    parser.add_argument("--out",default="outputs")
    args=parser.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    run(out,args.data)
