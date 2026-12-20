"""訓練價格預測模型。目標=log1p(price)。調參/選模型只看 valid;test 只在最後對「最終選定模型」評估一次。
用法: python -I scripts/05_train.py <data_split_dir> <out_dir> [要移除的特徵,逗號分隔]"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation import evaluate

warnings.filterwarnings("ignore")
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
DROP = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] else set()
pd.set_option("display.width", 200, "display.max_columns", 30)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

NUM = ["latitude", "longitude", "dist_midtown_km", "minimum_nights", "calculated_host_listings_count",
       "availability_365", "bedrooms", "beds", "baths"]
BOOL = ["is_studio", "shared_bath", "private_bath", "is_long_term"]
CAT = ["room_type", "neighbourhood_group", "neighbourhood", "property_type", "host_type", "license_status"]
NUM = [c for c in NUM if c not in DROP]; BOOL = [c for c in BOOL if c not in DROP]; CAT = [c for c in CAT if c not in DROP]
FEATS = NUM + BOOL + CAT
print("移除特徵:", sorted(DROP) or "無", "| 使用特徵數:", len(FEATS), flush=True)
# 刻意排除: number_of_reviews / reviews_per_month / number_of_reviews_ltm / rating / has_rating /
# last_review / days_since_review / recent_active (上線後才產生,洩漏) 、host_id、price 衍生欄位

tr, va, te = (pd.read_csv(f"{src}/{n}.csv") for n in ["train", "valid", "test"])
cats = {c: sorted(pd.concat([tr[c], va[c], te[c]]).astype(str).unique()) for c in CAT}  # 只取類別清單,不含標籤資訊
def prep(df):
    X = df[FEATS].copy()
    for b in BOOL: X[b] = X[b].astype(int)
    for c in CAT: X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    return X
Xtr, Xva, Xte = prep(tr), prep(va), prep(te)
ytr, yva = np.log1p(tr["price"].values), np.log1p(va["price"].values)
to_price = lambda z: np.expm1(np.clip(z, 0, None))
def ev(df, z): return evaluate(df["price"].values, to_price(z))
SEL = "MAE"   # 選模型的準則(valid, 美元尺度)

results = {}   # name -> dict(valid metrics, valid pred(log))
vpred = {}

# ---------- 1. Ridge ----------
Xr = lambda X: X.assign(**{c: X[c].astype(str) for c in CAT})
skew = [c for c in ["minimum_nights", "calculated_host_listings_count", "availability_365"] if c not in DROP]
def ridge_pipe(alpha):
    ct = ColumnTransformer([
        ("n", StandardScaler(), [c for c in NUM if c not in skew] + BOOL),
        ("s", Pipeline([("f", __import__("sklearn.preprocessing", fromlist=["FunctionTransformer"]).FunctionTransformer(np.log1p)),
                        ("s", StandardScaler())]), skew),
        ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT)])
    return Pipeline([("ct", ct), ("m", Ridge(alpha=alpha))])
best = None
for a in [0.3, 1, 3, 10, 30]:
    m = ridge_pipe(a).fit(Xr(Xtr), ytr); z = m.predict(Xr(Xva)); s = ev(va, z)[SEL]
    if best is None or s < best[0]: best = (s, a, m, z)
vpred["ridge"] = best[3]; results["ridge"] = ev(va, best[3]); results["ridge"]["alpha"] = best[1]
log("ridge", best[1], round(best[0], 2))

# ---------- 2. 訓練資料極端值要不要排除? (固定參數比較,valid 評估) ----------
base = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_child_samples=20, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, cat_smooth=10, cat_l2=10, metric="l1",
            verbose=-1, seed=0, num_threads=8)
def fit_lgb(params, X, y, Xv=None, yv=None, rounds=5000, es=100):
    ds = lgb.Dataset(X, y)
    if Xv is None: return lgb.train(params, ds, rounds)
    return lgb.train(params, ds, rounds, valid_sets=[lgb.Dataset(Xv, yv)],
                     callbacks=[lgb.early_stopping(es, verbose=False)])
keep = ~tr["price_outlier"].values
for name, mask in [("含全部 train", np.ones(len(tr), bool)), ("排除 price_outlier", keep)]:
    m = fit_lgb(base, Xtr[mask], ytr[mask], Xva, yva)
    e = ev(va, m.predict(Xva, num_iteration=m.best_iteration)); log("ablation", name, {k: round(v, 3) for k, v in e.items()})
    if name.startswith("排除"): e_ex = e
    else: e_all = e
USE_MASK = keep if e_ex["MAE"] < e_all["MAE"] else np.ones(len(tr), bool)
log("train 採用:", "排除 price_outlier" if USE_MASK is keep else "全部", "n =", int(USE_MASK.sum()))
Xt, yt = Xtr[USE_MASK], ytr[USE_MASK]

# ---------- 3. LightGBM 隨機搜尋 ----------
rng = np.random.RandomState(42); trials = []
for i in range(60):
    p = dict(base)
    p.update(objective=rng.choice(["regression", "huber", "regression_l1"]), learning_rate=float(np.exp(rng.uniform(np.log(.02), np.log(.1)))),
             num_leaves=int(rng.choice([15, 31, 63, 127, 255])), min_child_samples=int(rng.choice([5, 10, 20, 40, 80])),
             feature_fraction=float(rng.uniform(.5, 1)), bagging_fraction=float(rng.uniform(.5, 1)),
             lambda_l2=float(np.exp(rng.uniform(np.log(1e-3), np.log(30)))), cat_smooth=float(rng.choice([1, 5, 10, 30, 60])),
             cat_l2=float(rng.choice([1, 5, 10, 30])), max_cat_to_onehot=int(rng.choice([4, 8])), seed=i)
    if p["objective"] == "huber": p["alpha"] = 1.0
    m = fit_lgb(p, Xt, yt, Xva, yva)
    z = m.predict(Xva, num_iteration=m.best_iteration); e = ev(va, z)
    trials.append((e[SEL], p, m.best_iteration, e))
trials.sort(key=lambda t: t[0])
log("LGB top5 valid MAE:", [round(t[0], 2) for t in trials[:5]], "| worst:", round(trials[-1][0], 2))
print(pd.DataFrame([{**{k: v for k, v in t[1].items() if k in ["objective", "learning_rate", "num_leaves", "min_child_samples", "feature_fraction", "lambda_l2"]},
                     "iters": t[2], "MAE": t[3]["MAE"], "RMSE": t[3]["RMSE"], "log_MAE": t[3]["log_MAE"]} for t in trials[:5]]).round(3).to_string())

# 前 3 組參數各用 5 個 seed 平均,降低隨機性
lgb_models = []; zs = []
for _, p, it, _ in trials[:3]:
    for s in range(5):
        q = dict(p); q["seed"] = 1000 + s
        m = lgb.train(q, lgb.Dataset(Xt, yt), max(50, int(it * 1.0)))
        lgb_models.append(m); zs.append(m.predict(Xva))
z_lgb = np.mean(zs, axis=0); vpred["lightgbm"] = z_lgb; results["lightgbm"] = ev(va, z_lgb)
log("lightgbm (top3 x 5 seeds) valid:", {k: round(v, 3) for k, v in results["lightgbm"].items()})

# ---------- 4. CatBoost ----------
Xc = lambda X: X.assign(**{c: X[c].astype(str) for c in CAT})
cb_models = {}; best_cb = None
for depth in [6, 8]:
    for l2 in [3, 10]:
        m = CatBoostRegressor(iterations=4000, learning_rate=0.06, depth=depth, l2_leaf_reg=l2, loss_function="RMSE",
                              eval_metric="MAE", random_seed=0, verbose=0, thread_count=8, od_type="Iter", od_wait=150)
        m.fit(Xc(Xt), yt, cat_features=CAT, eval_set=(Xc(Xva), yva), use_best_model=True)
        z = m.predict(Xc(Xva)); s = ev(va, z)[SEL]; log("catboost depth", depth, "l2", l2, "iters", m.get_best_iteration(), "MAE", round(s, 2))
        if best_cb is None or s < best_cb[0]: best_cb = (s, m, z, depth, l2)
vpred["catboost"] = best_cb[2]; results["catboost"] = ev(va, best_cb[2]); results["catboost"].update(depth=best_cb[3], l2=best_cb[4])

# ---------- 5. 加權平均 (log 空間) ----------
ws = np.linspace(0, 1, 11); sc = [ev(va, w * vpred["lightgbm"] + (1 - w) * vpred["catboost"])[SEL] for w in ws]
w_best = float(ws[int(np.argmin(sc))]); z_ens = w_best * vpred["lightgbm"] + (1 - w_best) * vpred["catboost"]
vpred["ensemble"] = z_ens; results["ensemble"] = ev(va, z_ens); results["ensemble"]["w_lgb"] = w_best

tab = pd.DataFrame({k: {m: v[m] for m in ["MAE", "RMSE", "R2", "log_MAE", "log_RMSE", "log_R2"]} for k, v in results.items()}).T
print("\n===== VALID 比較 =====\n", tab.round(3).to_string())
final = tab[SEL].idxmin(); log("最終選定(依 valid", SEL, "):", final)

# ---------- 6. 殘差分析 (valid) ----------
zf = vpred[final]; vv = va.assign(pred=to_price(zf)); vv["abs_err"] = (vv["price"] - vv["pred"]).abs()
vv["log_err"] = (np.log1p(vv["pred"]) - np.log1p(vv["price"]))
for c in ["neighbourhood_group", "room_type"]:
    print(f"\n-- valid 誤差 by {c}\n", vv.groupby(c).agg(n=("id", "size"), MAE=("abs_err", "mean"), median_price=("price", "median"),
          log_bias=("log_err", "mean")).round(2).to_string())
vv["bucket"] = pd.cut(vv["price"], [0, 75, 125, 200, 400, 1e9], labels=["<=75", "75-125", "125-200", "200-400", ">400"])
print("\n-- valid 誤差 by 價格區間\n", vv.groupby("bucket", observed=True).agg(n=("id", "size"), MAE=("abs_err", "mean"), log_bias=("log_err", "mean")).round(2).to_string())

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].scatter(yva, zf, s=3, alpha=.3); lim = [2, 9]; ax[0].plot(lim, lim, "r--"); ax[0].set_xlabel("actual log1p(price)"); ax[0].set_ylabel("predicted"); ax[0].set_title(f"valid: {final}")
ax[1].hist(zf - yva, bins=80); ax[1].set_title("residual (log scale)"); plt.tight_layout(); plt.savefig(f"{out}/valid_pred_vs_actual.png", dpi=120); plt.close()

# ---------- 7. 特徵重要度 (LightGBM gain) ----------
imp = pd.Series(np.mean([m.feature_importance("gain") for m in lgb_models], axis=0), index=FEATS)
imp = (imp / imp.sum() * 100).sort_values(ascending=False); print("\n-- LightGBM 特徵重要度 (gain %)\n", imp.round(1).to_string())
plt.figure(figsize=(7, 6)); imp[::-1].plot.barh(); plt.title("LightGBM feature importance (gain %)"); plt.tight_layout(); plt.savefig(f"{out}/feature_importance.png", dpi=120); plt.close()

# ---------- 8. test: 只評估最終選定模型 + 基準線,一次 ----------
def predict(name, X):
    zl = np.mean([m.predict(X) for m in lgb_models], axis=0); zc = best_cb[1].predict(Xc(X))
    return {"ridge": lambda: best[2].predict(Xr(X)), "lightgbm": lambda: zl, "catboost": lambda: zc,
            "ensemble": lambda: w_best * zl + (1 - w_best) * zc}[name]()
zt = predict(final, Xte)
kk = ["room_type", "neighbourhood"]; c = tr.groupby(kk)["price"].agg(["count", "median"]); c = c[c["count"] >= 10]["median"]
gm = tr.groupby(["room_type", "neighbourhood_group"])["price"].median(); med = tr["price"].median()
bp = gm.reindex(pd.MultiIndex.from_frame(te[["room_type", "neighbourhood_group"]])).fillna(med).to_numpy()
bh = c.reindex(pd.MultiIndex.from_frame(te[kk])).to_numpy(); bp = np.where(np.isnan(bh), bp, bh)
test_res = {final: evaluate(te["price"].values, to_price(zt)), "baseline 房型x社區中位數": evaluate(te["price"].values, bp)}
valid_final = results[final]
print("\n===== TEST (只評估一次) =====\n", pd.DataFrame(test_res).T.round(3).to_string())
print("\nvalid vs test (最終模型):\n", pd.DataFrame({"valid": valid_final, "test": test_res[final]}).loc[["MAE", "RMSE", "R2", "log_MAE", "log_RMSE", "log_R2"]].round(3).to_string())

joblib.dump({"features": FEATS, "cats": cats, "lgb_models": lgb_models, "catboost": best_cb[1], "ridge": best[2],
             "w_lgb": w_best, "final": final, "use_mask_drop_outliers": bool(USE_MASK is keep)}, f"{out}/price_model.joblib")
pd.DataFrame({"id": te["id"], "price": te["price"], "pred": to_price(zt)}).to_csv(f"{out}/test_predictions.csv", index=False)
json.dump({"final": final, "valid": {k: float(v) for k, v in valid_final.items()},
           "test": {k: float(v) for k, v in test_res[final].items()},
           "baseline_test": {k: float(v) for k, v in test_res["baseline 房型x社區中位數"].items()},
           "all_valid": tab.round(4).to_dict("index")}, open(f"{out}/results.json", "w"), ensure_ascii=False, indent=1)
log("done")
