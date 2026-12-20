"""異常定價篩查: 以房東分組的 5 折交叉驗證取得全部房源的「樣本外」預測,評分、注入測試、SHAP 原因。
用法: python -I scripts/13_anomaly.py <airbnb_clean.csv> <external_features.csv> <out_dir>"""
import sys, os, json, numpy as np, pandas as pd, lightgbm as lgb, shap
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(__file__)); import pricing as P
src, ext, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
df = pd.read_csv(src).merge(pd.read_csv(ext), on="id", how="left"); MC = P.load("models_external"); F = MC["features"]
# 固定超參數: 取最終模型的第一個 LightGBM(不重新搜尋)
bst = MC["lgb_models"][0]; params = {k: v for k, v in bst.params.items() if k not in ("num_iterations", "early_stopping_round", "n_estimators", "num_boost_round")}
params.update(verbose=-1, num_threads=8); rounds = bst.current_iteration(); print("params:", {k: params[k] for k in ("objective", "learning_rate", "num_leaves")}, "rounds", rounds)
X = P.prep(df, MC); y = np.log1p(df.price.values); n = len(df); z = np.zeros(n); fold = np.zeros(n, int); models = []
for k, (a, b) in enumerate(GroupKFold(5).split(X, y, df.host_id)):
    m = lgb.train(params, lgb.Dataset(X.iloc[a], y[a]), rounds); z[b] = m.predict(X.iloc[b]); fold[b] = k; models.append(m)
mae = np.abs(df.price.values - np.expm1(np.clip(z, 0, None))).mean(); print(f"OOF MAE (n={n}) {mae:.2f} | 中位數絕對誤差 {np.median(np.abs(df.price.values - np.expm1(np.clip(z,0,None)))):.2f}")
r = y - z; edges = np.quantile(z, np.linspace(0, 1, 6)); edges[0], edges[-1] = -np.inf, np.inf
bi = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, 4)
q5 = np.array([np.quantile(r[bi == k], .05) for k in range(5)]); q95 = np.array([np.quantile(r[bi == k], .95) for k in range(5)]); sc = (q95 - q5) / 3.29
df["z"], df["pred"] = z, np.expm1(np.clip(z, 0, None)); df["score"] = r / sc[bi]; df["flag"] = (r < q5[bi]) | (r > q95[bi]); df["severe"] = df.score.abs() > 3
df["lo90"], df["hi90"] = np.expm1(np.clip(z + q5[bi], 0, None)), np.expm1(np.clip(z + q95[bi], 0, None)); df["bin"] = bi + 1; df["matched"] = df[P.EXT_KEY].notna()
print(f"\n標記(超出 90% 區間): {df.flag.mean():.1%} | 嚴重(|score|>3): {df.severe.sum()} 筆 ({df.severe.mean():.2%})")
print("\n標記率 依預測價箱(分箱邊界 USD):", [f"{np.expm1(max(e,0)):.0f}" if np.isfinite(e) else "inf" for e in edges]); print(df.groupby("bin").agg(n=("flag", "size"), 標記率=("flag", "mean"), 偏高=("score", lambda s: (s > 0).mean()), 嚴重=("severe", "sum")).round(3).to_string())
print("\n標記率 依房型:\n", df.groupby("room_type").flag.agg(["size", "mean"]).round(3).to_string())
po = df.price_outlier.values; print(f"\n既有極端值 price_outlier {po.sum()} 筆: 被標記 {df.flag[po].sum()},嚴重 {df.severe[po].sum()}")
# --- 注入測試: 隨機抽 500 筆竄改價格,看排名前 5% (k) 找回多少
rng = np.random.RandomState(0); K = int(.05 * n); rows = []
for fac in [10, 5, 3, 2]:
    for direc in ["up", "down"]:
        idx = rng.choice(np.where(~po)[0], 500, replace=False); yy = y.copy(); yy[idx] = np.log1p(df.price.values[idx] * (fac if direc == "up" else 1 / fac))
        s = np.abs((yy - z) / sc[bi]); top = np.argsort(-s)[:K]; fl = (yy - z < q5[bi]) | (yy - z > q95[bi])
        rows.append({"竄改": f"{'×' if direc=='up' else '÷'}{fac}", "recall@5%": np.isin(idx, top).mean(), "超出90%區間": fl[idx].mean(), "原本標記率(對照)": df.flag.mean()})
inj = pd.DataFrame(rows); print(f"\n== 注入測試(500 筆竄改價格; k={K} = 全部的 5%)\n", inj.round(3).to_string(index=False)); inj.to_csv(f"{out}/anomaly_injection.csv", index=False)
# --- 前 N 名的 SHAP 原因(各用預測它的那一折模型)
top = df.reindex(df.score.abs().sort_values(ascending=False).index).head(300).copy(); reasons = []
for k in range(5):
    sub = top[fold[top.index] == k]
    if len(sub) == 0: continue
    sv = shap.TreeExplainer(models[k]).shap_values(X.loc[sub.index])
    for i, ix in enumerate(sub.index):
        o = np.argsort(-np.abs(sv[i]))[:3]; reasons.append((ix, [f"{F[j]}={X.loc[ix, F[j]]}" + f" ({(np.exp(sv[i][j]) - 1) * 100:+.0f}%)" for j in o]))
for ix, rs in reasons:
    for t in range(3): top.loc[ix, f"reason{t+1}"] = rs[t]
top["direction"] = np.where(top.score > 0, "定價高於預期", "定價低於預期")
cols = ["id", "neighbourhood_group", "neighbourhood", "room_type", "property_type", "bedrooms", "beds", "baths", "price", "pred", "lo90", "hi90", "score", "direction", "severe", "matched", "reason1", "reason2", "reason3"]
top[cols].round(2).to_csv(f"{out}/anomaly_ranking.csv", index=False)
df[["id", "price", "pred", "lo90", "hi90", "score", "flag", "severe", "bin", "matched"]].round(3).to_csv(f"{out}/oof_scores_all.csv", index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 40); print("\n== 排名前 25\n", top[["id", "room_type", "bedrooms", "neighbourhood", "price", "pred", "score", "reason1"]].head(25).round(1).to_string(index=False))
