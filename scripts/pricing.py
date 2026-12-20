"""共用:載入模型、預測 log1p(價格)、路由(有外部特徵用 C,否則用 B)、查表式預測區間。"""
import json, numpy as np, pandas as pd, joblib
BOOL = ["is_studio", "shared_bath", "private_bath", "is_long_term"]
EXT_KEY = "x_accommodates"

REL = "https://github.com/kyocoolcool/nyc-airbnb-price-model/releases/download/v1.0.0"
# 資料夾 -> (Release 附件名, 位元組數, SHA-256);與 Release v1.0.0 一致
MODEL_ASSETS = {
    "models_no_avail": ("price_model_B_no_avail.joblib", 149719465, "caed51995456ccf8384edf8819e5b0a489c38527675070d433ceb9cfc5d30531"),
    "models_external": ("price_model_C_external.joblib", 69035273, "0e11a1c0410b04cb0782a15a2d7c7e9097300a275e0d9a133dc8d1d6c9773af4"),
}

def ensure_model(d):
    """模型檔不存在、或只是 Git LFS 指標檔(大小不符)時,從 GitHub Release 下載並驗證 SHA-256。"""
    import hashlib, os, urllib.request
    from pathlib import Path
    path = Path(d) / "price_model.joblib"; spec = MODEL_ASSETS.get(Path(d).name)
    if spec is None or (path.exists() and path.stat().st_size == spec[1]): return path
    name, size, sha = spec; tmp = path.with_suffix(".part"); path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with urllib.request.urlopen(f"{REL}/{name}", timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20): f.write(chunk); h.update(chunk)
    if h.hexdigest() != sha: tmp.unlink(missing_ok=True); raise RuntimeError(f"{name} 的 SHA-256 不符,已捨棄")
    os.replace(tmp, path); return path

def load(d): ensure_model(d); return joblib.load(f"{d}/price_model.joblib")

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
