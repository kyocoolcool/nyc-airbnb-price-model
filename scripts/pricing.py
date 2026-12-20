"""共用:載入模型、預測 log1p(價格)、路由(有外部特徵用 C,否則用 B)、查表式預測區間。"""
import json, numpy as np, pandas as pd, joblib
BOOL = ["is_studio", "shared_bath", "private_bath", "is_long_term"]
EXT_KEY = "x_accommodates"

def load(d): return joblib.load(f"{d}/price_model.joblib")

def prep(df, M):
    X = df[M["features"]].copy()
    for b in BOOL:
        if b in X: X[b] = X[b].astype(int)
    for c, cats in M["cats"].items(): X[c] = pd.Categorical(X[c].astype(str), categories=cats)
    return X

def predict_log(df, M):
    X = prep(df, M); zl = np.mean([m.predict(X) for m in M["lgb_models"]], 0)
    if M["final"] != "ensemble": return zl
    Xc = X.assign(**{c: X[c].astype(str) for c in M["cats"]})
    return M["w_lgb"] * zl + (1 - M["w_lgb"]) * M["catboost"].predict(Xc)

def predict_routed(df, MB, MC, route=True):
    """matched(有外部特徵) → C;否則 → B。route=False 時全部用 C。"""
    zc = predict_log(df, MC)
    if not route: return zc
    zb = predict_log(df, MB); matched = df[EXT_KEY].notna().values
    return np.where(matched, zc, zb)

def interval(z, calib, level="80"):
    """z: log1p 預測。回傳 (lo, hi) 美元。calib 為 interval_calib.json 內容。"""
    e = np.array(calib["edges"]); b = np.clip(np.searchsorted(e, z, side="right") - 1, 0, len(e) - 2)
    lo = np.array(calib[level]["lo"])[b]; hi = np.array(calib[level]["hi"])[b]
    return np.expm1(np.clip(z + lo, 0, None)), np.expm1(np.clip(z + hi, 0, None))
