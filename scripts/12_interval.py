"""定價參考區間: 用 valid 殘差做 split conformal(依預測價分箱),在 test 上量涵蓋率。
用法: python -I scripts/12_interval.py <data_split> <external_features.csv> <out_dir>"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); import pricing as P
from evaluation import evaluate
src, ext, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
x = pd.read_csv(ext); va, te = (pd.read_csv(f"{src}/{n}.csv").merge(x, on="id", how="left") for n in ["valid", "test"])
MB, MC = P.load("models_no_avail"), P.load("models_external")
yv, yt = np.log1p(va.price.values), np.log1p(te.price.values); mv, mt = va[P.EXT_KEY].notna().values, te[P.EXT_KEY].notna().values
# --- 1. 路由是否有效? 只用 valid 判斷
zC_v, zB_v = P.predict_log(va, MC), P.predict_log(va, MB); zR_v = np.where(mv, zC_v, zB_v)
ev = lambda z, m=slice(None): evaluate(va.price.values[m], np.expm1(np.clip(z[m], 0, None)))
print("VALID MAE  全部: C %.2f | B %.2f | 路由 %.2f" % (ev(zC_v)["MAE"], ev(zB_v)["MAE"], ev(zR_v)["MAE"]))
print("VALID MAE 未配對: C %.2f | B %.2f" % (ev(zC_v, ~mv)["MAE"], ev(zB_v, ~mv)["MAE"]))
print("VALID R2  全部: C %.3f | 路由 %.3f" % (ev(zC_v)["R2"], ev(zR_v)["R2"]))
use_route = ev(zR_v)["MAE"] < ev(zC_v)["MAE"]; print("採用路由:", use_route)
zv = zR_v if use_route else zC_v; zt = P.predict_routed(te, MB, MC, use_route)
# --- 2. 校準(valid): 預測價分 5 箱,各箱殘差分位數
r = yv - zv; edges = np.quantile(zv, np.linspace(0, 1, 6)); edges[0], edges[-1] = -np.inf, np.inf
b = np.clip(np.searchsorted(edges, zv, side="right") - 1, 0, 4)
calib = {"edges": [float(e) for e in edges], "route": bool(use_route), "n_cal": int(len(va))}
for lvl, (ql, qh) in {"80": (.10, .90), "90": (.05, .95)}.items():
    calib[lvl] = {"lo": [float(np.quantile(r[b == k], ql)) for k in range(5)], "hi": [float(np.quantile(r[b == k], qh)) for k in range(5)]}
json.dump(calib, open(f"{out}/interval_calib.json", "w"), indent=1)
# 對照: 單一全域分位數
g = {lvl: (np.quantile(r, ql), np.quantile(r, qh)) for lvl, (ql, qh) in {"80": (.10, .90), "90": (.05, .95)}.items()}
# --- 3. test 涵蓋率
pt = np.expm1(np.clip(zt, 0, None)); res = []
def cov(mask, name):
    for lvl in ["80", "90"]:
        lo, hi = P.interval(zt[mask], calib, lvl); y = te.price.values[mask]
        glo, ghi = np.expm1(np.clip(zt[mask] + g[lvl][0], 0, None)), np.expm1(np.clip(zt[mask] + g[lvl][1], 0, None))
        res.append({"group": name, "n": int(mask.sum()), "level": lvl, "coverage": float(((y >= lo) & (y <= hi)).mean()),
                    "coverage_global_ref": float(((y >= glo) & (y <= ghi)).mean()),
                    "median_width_usd": float(np.median(hi - lo)), "median_rel_width": float(np.median((hi - lo) / np.maximum(pt[mask], 1)))})
al = np.ones(len(te), bool); cov(al, "全部"); cov(mt, "有外部資料"); cov(~mt, "無外部資料")
for rt in te.room_type.unique(): cov((te.room_type == rt).values, rt)
eb = np.clip(np.searchsorted(edges, zt, side="right") - 1, 0, 4); pr = [(f"預測價箱{k+1}", eb == k) for k in range(5)]
for nm, mk in pr: cov(mk, nm)
R = pd.DataFrame(res); R.to_csv(f"{out}/interval_coverage_test.csv", index=False)
print("\n== TEST 涵蓋率\n", R.round(3).to_string(index=False))
print("\n各預測價箱 預測價範圍(USD):", [f"{np.expm1(max(e,0)):.0f}" if np.isfinite(e) else "inf" for e in edges])
print("TEST 路由模型 全部:", {k: round(v, 3) for k, v in evaluate(te.price.values, pt).items() if k in ['MAE', 'RMSE', 'R2']})
# 輸出給 UI 的樣本
lo8, hi8 = P.interval(zt, calib, "80"); lo9, hi9 = P.interval(zt, calib, "90")
pd.DataFrame({"id": te.id, "price": te.price, "pred": pt, "lo80": lo8, "hi80": hi8, "lo90": lo9, "hi90": hi9, "matched": mt}).to_csv(f"{out}/test_intervals.csv", index=False)
