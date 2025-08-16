import os, pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from joblib import dump
BASE = os.path.join(os.path.dirname(__file__), "..")
FEATS = os.path.join(BASE, "features.csv")
MODEL_DIR = os.path.join(BASE, "models"); os.makedirs(MODEL_DIR, exist_ok=True)
df = pd.read_csv(FEATS)
X = df.drop(columns=["label","filename"]).values.astype(np.float32)
y = (df["label"]=="positive").astype(int).values
Xtr, Xv, ytr, yv = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler(); Xtr_s = sc.fit_transform(Xtr); Xv_s = sc.transform(Xv)
clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xtr_s, ytr)
probs = clf.predict_proba(Xv_s)[:,1]; pred=(probs>=0.5).astype(int)
print(classification_report(yv, pred, digits=3))
try:
    print("ROC-AUC:", roc_auc_score(yv, probs))
except: pass
dump(sc, os.path.join(MODEL_DIR, "scaler.pkl")); dump(clf, os.path.join(MODEL_DIR, "model.pkl"))
print("Saved models/scaler.pkl and models/model.pkl")
