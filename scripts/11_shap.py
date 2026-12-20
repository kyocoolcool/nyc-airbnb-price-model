"""SHAP 分析(用 valid 資料,不碰 test)。用法: python -I scripts/11_shap.py <data_split> <external_features.csv> <model_dir> <out_dir>"""
import sys, os, numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, shap
src, ext, mdir, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
M = joblib.load(f"{mdir}/price_model.joblib"); FEATS, cats = M["features"], M["cats"]
x = pd.read_csv(ext); va = pd.read_csv(f"{src}/valid.csv").merge(x, on="id", how="left")
BOOL = ["is_studio", "shared_bath", "private_bath", "is_long_term"]; CAT = list(cats)
X = va[FEATS].copy()
for b in BOOL: X[b] = X[b].astype(int)
for c in CAT: X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
X = X.sample(2500, random_state=0).reset_index(drop=True)
sv = np.mean([shap.TreeExplainer(m).shap_values(X) for m in M["lgb_models"]], 0)   # log1p 價格尺度
XC = [c for c in x.columns if c != "id"]
imp = pd.DataFrame({"feature": FEATS, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
imp["pct"] = imp.mean_abs_shap / imp.mean_abs_shap.sum() * 100; imp["group"] = np.where(imp.feature.isin(XC), "external", "basic")
imp["approx_pct_effect"] = (np.expm1(imp.mean_abs_shap) * 100)  # 平均每次移動價格約 ±X%
imp.to_csv(f"{out}/shap_importance.csv", index=False)
print(imp.head(25).round(3).to_string(index=False)); print(imp.groupby("group").pct.sum().round(1))
Xn = X.copy()
for c in CAT: Xn[c] = Xn[c].cat.codes
shap.summary_plot(sv, Xn, max_display=20, show=False, plot_size=(9, 8)); plt.tight_layout(); plt.savefig(f"{out}/shap_beeswarm.png", dpi=130); plt.close()
shap.summary_plot(sv, Xn, plot_type="bar", max_display=20, show=False, plot_size=(8, 7)); plt.tight_layout(); plt.savefig(f"{out}/shap_bar.png", dpi=130); plt.close()
top = [f for f in imp.feature if f not in CAT][:6]
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for a, f in zip(ax.ravel(), top):
    j = FEATS.index(f); a.scatter(Xn[f], sv[:, j], s=4, alpha=.4); a.set_title(f); a.set_ylabel("SHAP (log price)"); a.axhline(0, c="gray", lw=.5)
    if Xn[f].nunique() > 20 and Xn[f].max() > 20 * max(Xn[f].median(), 1): a.set_xscale("symlog")
plt.tight_layout(); plt.savefig(f"{out}/shap_dependence.png", dpi=120); plt.close()
# 類別特徵:各類別平均 SHAP
for c in ["room_type", "neighbourhood_group", "property_type"]:
    j = FEATS.index(c); print(f"\n-- {c} 平均 SHAP / 對應價格倍率"); g = pd.DataFrame({"cat": X[c].astype(str), "s": sv[:, j]}).groupby("cat").s.agg(["mean", "size"]); g["x_price"] = np.exp(g["mean"]); print(g[g["size"] >= 20].sort_values("mean").round(3).to_string())
# 二元外部特徵(設施等):有 vs 無 的平均 SHAP 差(倍率)
rows = []
for f in XC:
    v = Xn[f]
    if v.dropna().isin([0, 1]).all() and v.notna().sum() > 200:
        j = FEATS.index(f); a, b = sv[v == 1, j], sv[v == 0, j]
        if len(a) >= 30 and len(b) >= 30: rows.append((f, int((v == 1).sum()), np.exp(a.mean() - b.mean())))
r = pd.DataFrame(rows, columns=["feature", "n_with", "x_price_with_vs_without"]).sort_values("x_price_with_vs_without")
r.to_csv(f"{out}/shap_binary_effects.csv", index=False); print("\n-- 二元特徵 有/無 價格倍率\n", pd.concat([r.head(8), r.tail(8)]).round(3).to_string(index=False))
