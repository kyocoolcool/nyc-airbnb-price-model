"""依 split_ids.csv 切分 airbnb_clean.csv -> data_split/{train,valid,test}.csv
用法: python -I scripts/03_apply_split.py <airbnb_clean.csv> <split_ids.csv> <out_dir>"""
import sys, os
import pandas as pd

clean, split, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
df = pd.read_csv(clean)
s = pd.read_csv(split, encoding="utf-8-sig")
assert s["id"].is_unique and set(s["id"]) == set(df["id"]), "split_ids 與 clean 資料的 id 不一致"
df = df.merge(s[["id", "split"]], on="id", how="left", validate="1:1")

print("excluded:\n", df[df["split"] == "excluded"][["id", "price", "room_type", "neighbourhood_group"]].to_string(index=False))
for name in ["train", "valid", "test"]:
    part = df[df["split"] == name].drop(columns="split")
    part.to_csv(f"{out}/{name}.csv", index=False)

d = df[df["split"] != "excluded"]
print("\nsizes:", d["split"].value_counts().to_dict())
print("\nprice summary by split\n", d.groupby("split")["price"].describe(percentiles=[.5, .95]).round(1).to_string())
print("\nborough share (%)\n", (pd.crosstab(d["split"], d["neighbourhood_group"], normalize="index") * 100).round(1).to_string())
print("\nroom_type share (%)\n", (pd.crosstab(d["split"], d["room_type"], normalize="index") * 100).round(1).to_string())
print("\nhas_rating share:", d.groupby("split")["has_rating"].mean().round(3).to_dict())
tr = set(d.loc[d["split"] == "train", "host_id"])
for n in ["valid", "test"]:
    h = d[d["split"] == n]
    print(f"{n}: {h['host_id'].isin(tr).mean():.1%} 的房源,其房東也出現在 train")
print("price_outlier(我的旗標) 落在各 split:", d.groupby("split")["price_outlier"].sum().to_dict())
