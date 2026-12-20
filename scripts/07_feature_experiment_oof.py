"""特徵實驗: 在『不含 availability_365』設定下,比較加入 空間近鄰價格特徵 / 目標編碼 / 比例特徵 的效果。
只用 train 建立特徵(train 內採 5-fold out-of-fold,避免用到自己的價格),只看 valid,不碰 test。
用法: python -I scripts/06_feature_experiment.py <data_split_dir>"""
import sys, os, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import KFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation import evaluate
warnings.filterwarnings("ignore"); pd.set_option("display.width", 200)
T0 = time.time()
src = sys.argv[1]
tr, va, te = (pd.read_csv(f"{src}/{n}.csv") for n in ["train", "valid", "test"])
tr = tr[~tr["price_outlier"]].reset_index(drop=True)            # 與上一輪『不含 availability』流程一致
NUM = ["latitude", "longitude", "dist_midtown_km", "minimum_nights", "calculated_host_listings_count", "bedrooms", "beds", "baths"]
BOOL = ["is_studio", "shared_bath", "private_bath", "is_long_term"]
CAT = ["room_type", "neighbourhood_group", "neighbourhood", "property_type", "host_type", "license_status"]
cats = {c: sorted(pd.concat([tr[c], va[c], te[c]]).astype(str).unique()) for c in CAT}
ycl = lambda df: np.clip(np.log1p(df["price"].values), None, np.log1p(tr["price"]).quantile(.995))
y_tr, y_va = np.log1p(tr["price"].values), np.log1p(va["price"].values)
y_tr_c = ycl(tr)

def km(df):  # 等距投影 (公里)
    return np.c_[df["longitude"].values * np.cos(np.radians(40.7)) * 111.32, df["latitude"].values * 110.57]

def knn_feats(q, qdf, pool_idx, Ks=(5, 20, 50)):
    """在 train 的 pool_idx 子集中,找同房型最近 K 筆的價格統計 (query 不在 pool 內,無需排除自己)。"""
    out = {f"knn{K}_{s}": np.full(len(qdf), np.nan) for K in Ks for s in ["med", "mean"]}; out["knn20_dist"] = np.full(len(qdf), np.nan)
    pool = tr.iloc[pool_idx]; P_all, y_all = km(pool), y_tr_c[pool_idx]
    for rt in qdf["room_type"].unique():
        pm = (pool["room_type"] == rt).values
        if pm.sum() < max(Ks) + 1: pm = np.ones(len(pool), bool)
        rows = np.where(qdf["room_type"].values == rt)[0]
        d, idx = NearestNeighbors(n_neighbors=max(Ks)).fit(P_all[pm]).kneighbors(q[rows]); yy = y_all[pm]
        for K in Ks:
            v = yy[idx[:, :K]]; out[f"knn{K}_med"][rows] = np.median(v, 1); out[f"knn{K}_mean"][rows] = v.mean(1)
        out["knn20_dist"][rows] = d[:, 19]
    return pd.DataFrame(out)

def te_feat(df, pool_idx, m=10):
    g = ["neighbourhood", "room_type"]; pool = tr.iloc[pool_idx]; yp = y_tr_c[pool_idx]
    key = df[g].astype(str).agg("|".join, axis=1); kp = pool[g].astype(str).agg("|".join, axis=1)
    s, c = pd.Series(yp).groupby(kp.values).sum(), kp.value_counts()
    prior = pool.assign(y=yp).groupby("room_type")["y"].mean(); p = df["room_type"].map(prior).fillna(yp.mean()).values
    S, C = key.map(s).fillna(0).values, key.map(c).fillna(0).values
    return pd.Series((S + m * p) / (C + m))

def extra(df, pool_idx, knn, te_):
    parts = []
    if knn: parts.append(knn_feats(km(df), df, pool_idx))
    if te_: parts.append(te_feat(df, pool_idx).rename("te_hood_room").to_frame())
    return pd.concat(parts, axis=1).set_index(df.index)

def build(df, is_train, knn=False, te_=False, ratio=False):
    X = df[NUM + BOOL].copy().astype(float)
    if ratio:
        X["beds_per_bedroom"] = df["beds"] / df["bedrooms"].clip(lower=1); X["baths_per_bedroom"] = df["baths"] / df["bedrooms"].clip(lower=1)
        X["rooms_total"] = df["bedrooms"] + df["baths"]
    if knn or te_:
        if is_train:   # 5-fold out-of-fold: 每列的特徵只用「其他折」的價格算出
            E = None
            for f_tr, f_va in KFold(5, shuffle=True, random_state=0).split(df):
                e = extra(df.iloc[f_va], f_tr, knn, te_)
                E = e if E is None else pd.concat([E, e])
            E = E.loc[df.index]
        else:
            E = extra(df, np.arange(len(tr)), knn, te_)
        X = pd.concat([X, E], axis=1)
    for c in CAT: X[c] = pd.Categorical(df[c].astype(str), categories=cats[c])
    return X

# 固定參數 = 上一輪(不含 availability)搜尋的第 1 名,確保只比較特徵
P0 = dict(objective="regression_l1", learning_rate=0.024, num_leaves=255, min_child_samples=10, feature_fraction=0.814, bagging_fraction=0.8,
          bagging_freq=1, lambda_l2=1.954, cat_smooth=10, cat_l2=10, metric="l1", verbose=-1, num_threads=8)
def run(name, **kw):
    Xt, Xv = build(tr, True, **kw), build(va, False, **kw); zs = []; its = []
    for s in range(3):
        m = lgb.train({**P0, "seed": s}, lgb.Dataset(Xt, y_tr), 5000, valid_sets=[lgb.Dataset(Xv, y_va)], callbacks=[lgb.early_stopping(100, verbose=False)])
        zs.append(m.predict(Xv, num_iteration=m.best_iteration)); its.append(m.best_iteration)
    e = evaluate(va["price"].values, np.expm1(np.clip(np.mean(zs, 0), 0, None)))
    print(f"[{time.time()-T0:4.0f}s] {name:28s} feats={Xt.shape[1]:2d} iters={int(np.mean(its)):4d} | " + " ".join(f"{k}={v:.3f}" for k, v in e.items()), flush=True)
    return Xt, e
run("B +空間近鄰價格(OOF)", knn=True)
run("C +目標編碼(OOF)", te_=True)
run("E 近鄰+目標編碼+比例(OOF)", knn=True, te_=True, ratio=True)
