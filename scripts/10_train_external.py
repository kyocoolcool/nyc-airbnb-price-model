"""最終訓練: 現有特徵(不含 availability_365) + 2026 外部房源屬性特徵(未配對=NaN)。
調參/選模型只看 valid(全部 valid);test 只對最終模型評估一次,並拆成 全部/配對/未配對。
用法: python -I scripts/10_train_external.py <data_split_dir> <external_features.csv> <out_dir> <prev_pred_dir...>"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
from catboost import CatBoostRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation import evaluate
warnings.filterwarnings("ignore"); pd.set_option("display.width", 220, "display.max_columns", 40)
src, ext, out = sys.argv[1:4]; prev = sys.argv[4:]; os.makedirs(out, exist_ok=True)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

x = pd.read_csv(ext); XC = [c for c in x.columns if c != "id"]
tr, va, te = (pd.read_csv(f"{src}/{n}.csv").merge(x, on="id", how="left") for n in ["train", "valid", "test"])
NUM = ["latitude", "longitude", "dist_midtown_km", "minimum_nights", "calculated_host_listings_count", "bedrooms", "beds", "baths"] + XC
BOOL = ["is_studio", "shared_bath", "private_bath", "is_long_term"]
CAT = ["room_type", "neighbourhood_group", "neighbourhood", "property_type", "host_type", "license_status"]
FEATS = NUM + BOOL + CAT
cats = {c: sorted(pd.concat([tr[c], va[c], te[c]]).astype(str).unique()) for c in CAT}
def prep(df):
    X = df[FEATS].copy()
    for b in BOOL: X[b] = X[b].astype(int)
    for c in CAT: X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    return X
Xtr, Xva, Xte = prep(tr), prep(va), prep(te)
ytr, yva = np.log1p(tr["price"].values), np.log1p(va["price"].values)
to_price = lambda z: np.expm1(np.clip(z, 0, None))
ev = lambda df, z: evaluate(df["price"].values, to_price(z))
mva = va["x_accommodates"].notna().values; mte = te["x_accommodates"].notna().values
log(f"特徵數 {len(FEATS)} | 配對率 train {tr['x_accommodates'].notna().mean():.1%} valid {mva.mean():.1%} test {mte.mean():.1%}")

base = dict(objective="regression_l1", learning_rate=0.03, num_leaves=63, min_child_samples=20, feature_fraction=0.7, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=2.0, cat_smooth=10, cat_l2=10, metric="l1", verbose=-1, seed=0, num_threads=8)
def fit(params, X, y, Xv=None, yv=None, rounds=5000):
    if Xv is None: return lgb.train(params, lgb.Dataset(X, y), rounds)
    return lgb.train(params, lgb.Dataset(X, y), rounds, valid_sets=[lgb.Dataset(Xv, yv)], callbacks=[lgb.early_stopping(100, verbose=False)])

# 1. 訓練集極端值要不要排除 (valid MAE 決定)
keep = ~tr["price_outlier"].values; ab = {}
for nm, mk in [("all", np.ones(len(tr), bool)), ("excl", keep)]:
    m = fit(base, Xtr[mk], ytr[mk], Xva, yva); ab[nm] = ev(va, m.predict(Xva, num_iteration=m.best_iteration))["MAE"]; log("ablation", nm, round(ab[nm], 3))
MASK = keep if ab["excl"] < ab["all"] else np.ones(len(tr), bool); log("train 採用:", "排除 outlier" if MASK is keep else "全部", int(MASK.sum()))
Xt, yt = Xtr[MASK], ytr[MASK]

# 2. LightGBM 隨機搜尋 (30 組)
rng = np.random.RandomState(7); trials = []
for i in range(30):
    p = dict(base); p.update(objective=rng.choice(["regression", "huber", "regression_l1"]), learning_rate=float(np.exp(rng.uniform(np.log(.02), np.log(.08)))),
        num_leaves=int(rng.choice([15, 31, 63, 127])), min_child_samples=int(rng.choice([5, 10, 20, 40])), feature_fraction=float(rng.uniform(.4, .9)),
        bagging_fraction=float(rng.uniform(.6, 1)), lambda_l2=float(np.exp(rng.uniform(np.log(1e-3), np.log(30)))), cat_smooth=float(rng.choice([5, 10, 30, 60])),
        cat_l2=float(rng.choice([1, 5, 10, 30])), seed=i)
    if p["objective"] == "huber": p["alpha"] = 1.0
    m = fit(p, Xt, yt, Xva, yva); e = ev(va, m.predict(Xva, num_iteration=m.best_iteration)); trials.append((e["MAE"], p, m.best_iteration, e))
    if i % 5 == 4: log(f"search {i+1}/30 best so far {min(t[0] for t in trials):.2f}")
trials.sort(key=lambda t: t[0])
print(pd.DataFrame([{**{k: v for k, v in t[1].items() if k in ["objective", "learning_rate", "num_leaves", "min_child_samples", "feature_fraction", "lambda_l2"]}, "iters": t[2], "MAE": t[3]["MAE"], "log_MAE": t[3]["log_MAE"]} for t in trials[:5]]).round(3).to_string())
lgb_models, zs = [], []
for _, p, it, _ in trials[:3]:
    for s in range(3):
        q = dict(p); q["seed"] = 1000 + s; m = lgb.train(q, lgb.Dataset(Xt, yt), max(50, it)); lgb_models.append(m); zs.append(m.predict(Xva))
z_lgb = np.mean(zs, 0); vp = {"lightgbm": z_lgb}; res = {"lightgbm": ev(va, z_lgb)}; log("lightgbm valid", {k: round(v, 3) for k, v in res["lightgbm"].items()})

# 3. CatBoost
Xc = lambda X: X.assign(**{c: X[c].astype(str) for c in CAT}); best_cb = None
for l2 in [3, 10]:
    m = CatBoostRegressor(iterations=4000, learning_rate=0.06, depth=6, l2_leaf_reg=l2, loss_function="RMSE", eval_metric="MAE", random_seed=0, verbose=0, thread_count=8, od_type="Iter", od_wait=150)
    m.fit(Xc(Xt), yt, cat_features=CAT, eval_set=(Xc(Xva), yva), use_best_model=True); z = m.predict(Xc(Xva)); s = ev(va, z)["MAE"]; log("catboost l2", l2, "iters", m.get_best_iteration(), "MAE", round(s, 2))
    if best_cb is None or s < best_cb[0]: best_cb = (s, m, z)
vp["catboost"] = best_cb[2]; res["catboost"] = ev(va, best_cb[2])
ws = np.linspace(0, 1, 11); w = float(ws[int(np.argmin([ev(va, a * vp["lightgbm"] + (1 - a) * vp["catboost"])["MAE"] for a in ws]))])
vp["ensemble"] = w * vp["lightgbm"] + (1 - w) * vp["catboost"]; res["ensemble"] = ev(va, vp["ensemble"]); res["ensemble"]["w_lgb"] = w
tab = pd.DataFrame({k: {m: v[m] for m in ["MAE", "RMSE", "R2", "log_MAE", "log_RMSE", "log_R2"]} for k, v in res.items()}).T
print("\n===== VALID (全部 valid) =====\n", tab.round(3).to_string()); final = tab["MAE"].idxmin(); log("最終選定:", final, "| w_lgb", w)
zv = vp[final]
print("\nvalid 配對/未配對:\n", pd.DataFrame({"配對": ev(va[mva], zv[mva]), "未配對": ev(va[~mva], zv[~mva])}).loc[["MAE", "RMSE", "R2", "log_MAE", "log_R2"]].round(3).to_string())

imp = pd.Series(np.mean([m.feature_importance("gain") for m in lgb_models], 0), index=FEATS); imp = (imp / imp.sum() * 100).sort_values(ascending=False)
print("\n特徵重要度 top 20 (gain %)\n", imp.head(20).round(1).to_string()); print("外部特徵合計:", round(imp[XC].sum(), 1), "%")
plt.figure(figsize=(7, 7)); imp.head(25)[::-1].plot.barh(); plt.title("feature importance (gain %)"); plt.tight_layout(); plt.savefig(f"{out}/feature_importance.png", dpi=120); plt.close()

# 4. test: 只評估最終模型一次
zl = np.mean([m.predict(Xte) for m in lgb_models], 0); zc = best_cb[1].predict(Xc(Xte))
zt = {"lightgbm": zl, "catboost": zc, "ensemble": w * zl + (1 - w) * zc}[final]; pt = to_price(zt)
cols = ["MAE", "RMSE", "R2", "log_MAE", "log_RMSE", "log_R2"]
rows = {"本次模型(+外部特徵)": {"全部": evaluate(te["price"].values, pt), "配對": evaluate(te["price"].values[mte], pt[mte]), "未配對": evaluate(te["price"].values[~mte], pt[~mte])}}
for d in prev:
    p = pd.read_csv(f"{d}/test_predictions.csv").set_index("id").reindex(te["id"])["pred"].values
    rows[f"前一版 {os.path.basename(d.rstrip('/'))}"] = {"全部": evaluate(te["price"].values, p), "配對": evaluate(te["price"].values[mte], p[mte]), "未配對": evaluate(te["price"].values[~mte], p[~mte])}
print("\n===== TEST (只評估一次) =====")
for sub in ["全部", "配對", "未配對"]:
    n = len(te) if sub == "全部" else int(mte.sum() if sub == "配對" else (~mte).sum())
    print(f"\n-- {sub} (n={n})\n", pd.DataFrame({k: v[sub] for k, v in rows.items()}).T[cols].round(3).to_string())
joblib.dump({"features": FEATS, "cats": cats, "lgb_models": lgb_models, "catboost": best_cb[1], "w_lgb": w, "final": final}, f"{out}/price_model.joblib")
pd.DataFrame({"id": te["id"], "price": te["price"], "pred": pt, "matched": mte}).to_csv(f"{out}/test_predictions.csv", index=False)
json.dump({"final": final, "valid_all": tab.round(4).to_dict("index"), "test": {k: {s: {m: float(vv) for m, vv in r.items()} for s, r in v.items()} for k, v in rows.items()}}, open(f"{out}/results.json", "w"), ensure_ascii=False, indent=1)
log("done")
