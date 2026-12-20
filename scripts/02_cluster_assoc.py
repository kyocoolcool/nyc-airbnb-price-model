"""分群 (KMeans)、房東類型比較、關聯規則 (Apriori)
用法: python -I scripts/02_cluster_assoc.py <airbnb_clean.csv> <out_dir>"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from mlxtend.frequent_patterns import apriori, association_rules

src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
pd.set_option("display.width", 220, "display.max_columns", 40)
sns.set_theme(style="whitegrid")
df = pd.read_csv(src)
d = df[~df["price_outlier"]].reset_index(drop=True)
print("rows used:", len(d))

# ---------- A. KMeans ----------
feats = ["log_price", "bedrooms", "beds", "baths", "minimum_nights", "availability_365",
         "number_of_reviews", "reviews_per_month", "calculated_host_listings_count", "dist_midtown_km"]
X = d[feats].copy()
for c in ["minimum_nights", "number_of_reviews", "reviews_per_month", "calculated_host_listings_count"]:
    X[c] = np.log1p(X[c])
Xs = StandardScaler().fit_transform(X)

rng = np.random.RandomState(0); idx = rng.choice(len(Xs), 5000, replace=False)
ks = range(2, 9); inertia, sil = [], []
for k in ks:
    km = KMeans(k, n_init=10, random_state=0).fit(Xs)
    inertia.append(km.inertia_); sil.append(silhouette_score(Xs[idx], km.labels_[idx]))
print("silhouette:", dict(zip(ks, np.round(sil, 3))))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(list(ks), inertia, "o-"); ax[0].set_title("Elbow (inertia)")
ax[1].plot(list(ks), sil, "o-"); ax[1].set_title("Silhouette")
plt.tight_layout(); plt.savefig(f"{out}/10_k_select.png", dpi=120); plt.close()

K = 5  # 輪廓係數與可解釋性之間取平衡,見上方輸出
km = KMeans(K, n_init=20, random_state=0).fit(Xs); d["cluster"] = km.labels_
prof = d.groupby("cluster").agg(
    n=("id", "size"), price_med=("price", "median"), bedrooms=("bedrooms", "mean"), baths=("baths", "mean"),
    min_nights=("minimum_nights", "median"), avail=("availability_365", "mean"),
    reviews=("number_of_reviews", "median"), rpm=("reviews_per_month", "median"),
    host_listings=("calculated_host_listings_count", "median"), dist_km=("dist_midtown_km", "median"),
    rating=("rating", "mean")).round(2)
print("\n== cluster profile\n", prof.to_string())
for c in ["neighbourhood_group", "room_type", "host_type"]:
    print(f"\n{c} share per cluster (%)\n", (pd.crosstab(d["cluster"], d[c], normalize="index") * 100).round(1).to_string())

p = PCA(2, random_state=0).fit(Xs); Z = p.transform(Xs)
print("\nPCA explained var:", p.explained_variance_ratio_.round(3))
plt.figure(figsize=(7, 6))
sns.scatterplot(x=Z[:, 0], y=Z[:, 1], hue=d["cluster"], palette="tab10", s=6, alpha=.5, linewidth=0)
plt.title("KMeans clusters (PCA 2D)"); plt.tight_layout(); plt.savefig(f"{out}/11_cluster_pca.png", dpi=120); plt.close()
plt.figure(figsize=(7, 7))
sns.scatterplot(data=d, x="longitude", y="latitude", hue="cluster", palette="tab10", s=4, alpha=.5, linewidth=0)
plt.title("Clusters on map"); plt.tight_layout(); plt.savefig(f"{out}/12_cluster_map.png", dpi=120); plt.close()
z = (prof[["price_med", "bedrooms", "min_nights", "avail", "rpm", "host_listings", "dist_km"]] -
     prof[["price_med", "bedrooms", "min_nights", "avail", "rpm", "host_listings", "dist_km"]].mean()) / \
    prof[["price_med", "bedrooms", "min_nights", "avail", "rpm", "host_listings", "dist_km"]].std()
plt.figure(figsize=(8, 4)); sns.heatmap(z, annot=prof[z.columns], fmt=".4g", cmap="vlag", center=0)
plt.title("Cluster profile (color = z-score, text = raw)"); plt.tight_layout(); plt.savefig(f"{out}/13_cluster_heat.png", dpi=120); plt.close()
d.to_csv(f"{out}/clustered.csv", index=False)

# ---------- B. 房東類型比較 ----------
print("\n== host_type comparison")
hg = d.groupby("host_type", observed=True).agg(
    n=("id", "size"), price_med=("price", "median"), rating=("rating", "mean"), has_rating=("has_rating", "mean"),
    avail=("availability_365", "mean"), long_term=("is_long_term", "mean"), rpm=("reviews_per_month", "median"),
    manhattan=("neighbourhood_group", lambda s: (s == "Manhattan").mean()),
    entire=("room_type", lambda s: (s == "Entire home/apt").mean()),
    licensed=("license_status", lambda s: (s == "licensed").mean())).round(3)
print(hg.to_string())
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, c in zip(ax, ["price", "rating", "availability_365"]):
    sns.boxplot(data=d[d[c].notna() & (d["price"] < 600)], x="host_type", y=c, ax=a); a.set_title(c)
plt.tight_layout(); plt.savefig(f"{out}/14_host_type.png", dpi=120); plt.close()

# ---------- C. 關聯規則: 什麼組合與「高評分」「高價」「高需求」同時出現 ----------
t = pd.DataFrame(index=d.index)
for c in ["neighbourhood_group", "room_type", "host_type", "property_group", "license_status"]:
    for v in d[c].dropna().unique(): t[f"{c}={v}"] = d[c] == v
t["long_term"] = d["is_long_term"]; t["short_term"] = ~d["is_long_term"]
t["bedrooms>=2"] = d["bedrooms"] >= 2; t["shared_bath"] = d["shared_bath"]
t["close_to_midtown(<5km)"] = d["dist_midtown_km"] < 5
t["PRICE_HIGH"] = d["price"] >= d["price"].quantile(.75)
t["RATING_HIGH"] = d["rating"] >= 4.9
t["DEMAND_HIGH"] = d["reviews_per_month"] >= d["reviews_per_month"].quantile(.75)
t["AVAIL_LOW"] = d["availability_365"] <= 90
fi = apriori(t, min_support=0.03, use_colnames=True)
rules = association_rules(fi, metric="lift", min_threshold=1.2)
for target in ["PRICE_HIGH", "RATING_HIGH", "DEMAND_HIGH"]:
    r = rules[rules["consequents"].apply(lambda s: s == frozenset([target]))].copy()
    r = r[r["confidence"] >= 0.4].sort_values("lift", ascending=False).head(8)
    r["antecedents"] = r["antecedents"].apply(lambda s: " & ".join(sorted(s)))
    print(f"\n== rules -> {target} (base rate {t[target].mean():.2f})")
    print(r[["antecedents", "support", "confidence", "lift"]].round(3).to_string(index=False))
rules.assign(antecedents=rules["antecedents"].apply(lambda s: " & ".join(sorted(s))),
             consequents=rules["consequents"].apply(lambda s: " & ".join(sorted(s))))\
     .sort_values("lift", ascending=False).to_csv(f"{out}/association_rules.csv", index=False)
print("\ndone ->", out)
