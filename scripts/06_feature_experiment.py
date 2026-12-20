"""特徵實驗: 在『不含 availability_365』設定下,比較加入 空間近鄰價格特徵 / 目標編碼 / 比例特徵 的效果。
只用 train 建立特徵(train 內採 leave-one-out,避免用到自己的價格),只看 valid,不碰 test。
用法: python -I scripts/06_feature_experiment.py <data_split_dir>"""
import sys, os, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.neighbors import NearestNeighbors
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

def knn_feats(q, qdf, loo, Ks=(5, 20, 50)):
    """對 q 中每列,在 train 同房型房源裡找最近 K 筆,回傳其價格統計。loo=True 時排除自己。"""
    out = {f"knn{K}_{s}": np.full(len(qdf), np.nan) for K in Ks for s in ["med", "mean"]}; out["knn20_dist"] = np.full(len(qdf), np.nan)
    P_all, y_all = km(tr), y_tr_c
    for rt in qdf["room_type"].unique():
        pm = (tr["room_type"] == rt).values
        if pm.sum() < max(Ks) + 2: pm = np.ones(len(tr), bool)
        P, yy = P_all[pm], y_all[pm]; pool_ids = np.where(pm)[0]
        rows = np.where(qdf["room_type"].values == rt)[0]
        kmax = max(Ks) + (1 if loo else 0)
        d, idx = NearestNeighbors(n_neighbors=kmax).fit(P).kneighbors(q[rows])
        if loo:   # 去掉自己 (query 列在 train 的位置 = rows;對應 pool 內的位置)
            own = np.searchsorted(pool_ids, rows)
            m = idx == own[:, None]; m[~m.any(1), -1] = True
            idx = idx[~m].reshape(len(rows), -1); d = d[~m].reshape(len(rows), -1)
        for K in Ks:
            v = yy[idx[:, :K]]; out[f"knn{K}_med"][rows] = np.median(v, 1); out[f"knn{K}_mean"][rows] = v.mean(1)
        out["knn20_dist"][rows] = d[:, 19]
    return pd.DataFrame(out)

def te_feat(df, loo, m=10):
    g = ["neighbourhood", "room_type"]; key = df[g].astype(str).agg("|".join, axis=1)
    ktr = tr[g].astype(str).agg("|".join, axis=1)
    s, c = pd.Series(y_tr_c).groupby(ktr).sum(), ktr.value_counts()
    prior = tr.assign(y=y_tr_c).groupby("room_type")["y"].mean()
    p = df["room_type"].map(prior).fillna(y_tr_c.mean()).values
    S, C = key.map(s).fillna(0).values, key.map(c).fillna(0).values
    if loo: S, C = S - y_tr_c, C - 1
    return pd.Series((S + m * p) / (C + m), name="te_hood_room")

def build(df, loo, knn=False, te_=False, ratio=False):
    X = df[NUM + BOOL].copy().astype(float)
    if ratio:
        X["beds_per_bedroom"] = df["beds"] / df["bedrooms"].clip(lower=1); X["baths_per_bedroom"] = df["baths"] / df["bedrooms"].clip(lower=1)
        X["rooms_total"] = df["bedrooms"] + df["baths"]
    if knn: X = pd.concat([X, knn_feats(km(df), df, loo).set_index(X.index)], axis=1)
    if te_: X["te_hood_room"] = te_feat(df, loo).values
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
run("A 現狀(無新特徵)")
run("B +空間近鄰價格", knn=True)
run("C +目標編碼", te_=True)
run("D +比例特徵", ratio=True)
run("E 近鄰+目標編碼+比例", knn=True, te_=True, ratio=True)
