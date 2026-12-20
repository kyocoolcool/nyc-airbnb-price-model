"""外部特徵實驗 (只看 valid,不碰 test)。只能比較『配對到 2026 資料』的房源。
用法: python -I scripts/09_external_experiment.py <data_split_dir> <external_features.csv>"""
import sys, os, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation import evaluate
warnings.filterwarnings("ignore"); pd.set_option("display.width", 220)
T0 = time.time(); src, ext = sys.argv[1:3]
tr, va = pd.read_csv(f"{src}/train.csv"), pd.read_csv(f"{src}/valid.csv")
te = pd.read_csv(f"{src}/test.csv")
x = pd.read_csv(ext); XC = [c for c in x.columns if c != "id"]
tr, va = [d[~d["price_outlier"]].merge(x, on="id", how="left") if d is tr else d.merge(x, on="id", how="left") for d in (tr, va)]
mt, mv = tr["x_accommodates"].notna().values, va["x_accommodates"].notna().values
print(f"train 配對 {mt.sum()}/{len(tr)} | valid 配對 {mv.sum()}/{len(va)}")
NUM = ["latitude", "longitude", "dist_midtown_km", "minimum_nights", "calculated_host_listings_count", "bedrooms", "beds", "baths"]
BOOL = ["is_studio", "shared_bath", "private_bath", "is_long_term"]
CAT = ["room_type", "neighbourhood_group", "neighbourhood", "property_type", "host_type", "license_status"]
cats = {c: sorted(pd.concat([tr[c], va[c], te[c]]).astype(str).unique()) for c in CAT}
def X(df, ext_on):
    Z = df[NUM + BOOL].astype(float)
    if ext_on: Z = pd.concat([Z, df[XC]], axis=1)
    for c in CAT: Z[c] = pd.Categorical(df[c].astype(str), categories=cats[c])
    return Z
y = lambda d: np.log1p(d["price"].values)
CFG = {"大(255葉)": dict(objective="regression_l1", learning_rate=0.024, num_leaves=255, min_child_samples=10, feature_fraction=0.814, bagging_fraction=.8, bagging_freq=1, lambda_l2=1.954),
       "小(31葉)": dict(objective="regression_l1", learning_rate=0.03, num_leaves=31, min_child_samples=20, feature_fraction=0.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=3.0)}
def run(name, trm, ext_on, cfg):
    d_tr, d_va = tr[trm], va[mv]; Xt, Xv = X(d_tr, ext_on), X(d_va, ext_on); zs, its = [], []
    for s in range(5):
        p = dict(CFG[cfg], cat_smooth=10, cat_l2=10, metric="l1", verbose=-1, num_threads=8, seed=s)
        m = lgb.train(p, lgb.Dataset(Xt, y(d_tr)), 5000, valid_sets=[lgb.Dataset(Xv, y(d_va))], callbacks=[lgb.early_stopping(100, verbose=False)])
        zs.append(m.predict(Xv, num_iteration=m.best_iteration)); its.append(m.best_iteration)
    e = evaluate(d_va["price"].values, np.expm1(np.clip(np.mean(zs, 0), 0, None)))
    print(f"[{time.time()-T0:4.0f}s] {name:34s} cfg={cfg:8s} n_train={len(d_tr):5d} n_valid={len(d_va)} | MAE={e['MAE']:.2f} RMSE={e['RMSE']:.2f} R2={e['R2']:.3f} logMAE={e['log_MAE']:.3f} logR2={e['log_R2']:.3f}", flush=True)
    return m, Xt
allt = np.ones(len(tr), bool); res = {}
for cfg in CFG:
    run("A  現有特徵 (僅配對 train)", mt, False, cfg)
    m, Xt = run("F  +外部特徵 (僅配對 train)", mt, True, cfg)
    run("A' 現有特徵 (全部 train)", allt, False, cfg)
    run("F' +外部特徵 (全部 train,未配對=NaN)", allt, True, cfg)
imp = pd.Series(m.feature_importance("gain"), index=Xt.columns); imp = (imp / imp.sum() * 100).sort_values(ascending=False)
print("\n最後一個 F 模型 特徵重要度 top 15 (gain %)\n", imp.head(15).round(1).to_string())
print("外部特徵合計占比:", round(imp[XC].sum(), 1), "%")
