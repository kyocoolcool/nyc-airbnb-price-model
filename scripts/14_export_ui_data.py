"""輸出 UI 用資料: 隨機抽樣的 test 房源(預測 + 區間 + SHAP 原因)與異常排名。用法: python -I scripts/14_export_ui_data.py <data_split> <external_features.csv> <app_dir>"""
import sys, os, re, json, numpy as np, pandas as pd, shap
sys.path.insert(0, os.path.dirname(__file__)); import pricing as P
src, ext, app = sys.argv[1:4]
te = pd.read_csv(f"{src}/test.csv").merge(pd.read_csv(ext), on="id", how="left"); iv = pd.read_csv(f"{app}/test_intervals.csv").set_index("id")
MB, MC = P.load("models_no_avail"), P.load("models_external")
smp = pd.concat([g[g.price < 2000].sample(min(len(g), 8), random_state=1) for _, g in te.groupby("neighbourhood_group")]).reset_index(drop=True)
def fmt(v):
    if isinstance(v, (float, np.floating)): return round(float(v), 3)
    if isinstance(v, (np.integer,)): return int(v)
    return v
items = []
for _, r in smp.iterrows():
    d = pd.DataFrame([r]); M = MC if pd.notna(r[P.EXT_KEY]) else MB; X = P.prep(d, M)
    sv = np.mean([shap.TreeExplainer(m).shap_values(X)[0] for m in M["lgb_models"]], 0); o = np.argsort(-np.abs(sv))[:5]
    i = iv.loc[r["id"]]
    items.append({"id": int(r["id"]), "borough": r.neighbourhood_group, "hood": r.neighbourhood, "room_type": r.room_type, "property_type": r.property_type, "bedrooms": fmt(r.bedrooms), "beds": fmt(r.beds), "baths": fmt(r.baths),
        "min_nights": int(r.minimum_nights), "host_listings": int(r.calculated_host_listings_count), "dist_km": round(float(r.dist_midtown_km), 1), "price": float(r.price),
        "pred": round(float(i.pred), 1), "lo80": round(float(i.lo80), 1), "hi80": round(float(i.hi80), 1), "lo90": round(float(i.lo90), 1), "hi90": round(float(i.hi90), 1),
        "model": "C" if M is MC else "B", "why": [{"feature": M["features"][j], "value": fmt(X.iloc[0, j]) if not hasattr(X.iloc[0, j], "lower") else str(X.iloc[0, j]), "pct": round(float((np.exp(sv[j]) - 1) * 100), 1)} for j in o]})
an = pd.read_csv(f"{app}/anomaly_ranking.csv").head(120); rows = []
for _, r in an.iterrows():
    why = []
    for t in (1, 2, 3):
        m = re.match(r"(.+?)=(.*) \(([+-]\d+)%\)$", str(r[f"reason{t}"]))
        if m: why.append({"feature": m[1], "value": m[2][:14], "pct": int(m[3])})
    rows.append({"id": int(r["id"]), "borough": r.neighbourhood_group, "hood": r.neighbourhood, "room_type": r.room_type, "property_type": r.property_type, "bedrooms": fmt(r.bedrooms), "price": float(r.price),
                 "pred": float(r.pred), "lo90": float(r.lo90), "hi90": float(r.hi90), "score": float(r.score), "severe": bool(r.severe), "matched": bool(r.matched), "why": why})
cov = pd.read_csv(f"{app}/interval_coverage_test.csv"); inj = pd.read_csv(f"{app}/anomaly_injection.csv")
json.dump({"samples": items, "anomalies": rows, "coverage": cov.to_dict("records"), "injection": inj.to_dict("records")}, open(f"{app}/ui_data.json", "w"), ensure_ascii=False)
print(len(items), "samples;", len(rows), "anomalies;", os.path.getsize(f"{app}/ui_data.json") // 1024, "KB"); print(pd.DataFrame(items)[["price", "pred", "lo80", "hi80", "model"]].assign(inside=lambda d: (d.price >= d.lo80) & (d.price <= d.hi80)).inside.mean())
