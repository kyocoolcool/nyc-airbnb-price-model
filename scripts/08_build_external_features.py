"""從 Inside Airbnb 2026-09-14 完整版 listings 抽取『房源屬性型』特徵 (以 id 對應)。
刻意不取: price、review_scores_*、host_is_superhost、availability_*、estimated_*(未來資訊或上線後結果)。
用法: python -I scripts/08_build_external_features.py <listings.csv> <out.csv>"""
import sys, json
import numpy as np, pandas as pd
src, dst = sys.argv[1:3]
n = pd.read_csv(src, low_memory=False)
out = pd.DataFrame({"id": n["id"]})
out["x_accommodates"] = n["accommodates"]
am = n["amenities"].fillna("[]").map(lambda s: [a.lower() for a in json.loads(s)])
out["x_n_amenities"] = am.map(len)
KW = {"ac": "air conditioning", "washer": "washer", "dryer": "dryer", "elevator": "elevator", "gym": "gym", "pool": "pool",
      "hot_tub": "hot tub", "free_parking_premises": "free parking on premises", "paid_parking": "paid parking",
      "patio_balcony": "patio or balcony", "workspace": "dedicated workspace", "tv": "tv", "dishwasher": "dishwasher",
      "bathtub": "bathtub", "self_checkin": "self check-in", "pets": "pets allowed", "crib": "crib", "ev_charger": "ev charger",
      "bbq": "bbq", "long_term": "long term stays allowed", "breakfast": "breakfast", "private_entrance": "private entrance",
      "security_cam": "security cameras", "bedroom_lock": "lock on bedroom door", "sound": "sound system", "fireplace": "fireplace",
      "luggage": "luggage dropoff", "building_staff": "building staff", "kitchen": "kitchen", "washer_free": "free washer",
      "city_view": "city skyline view", "any_view": " view", "wifi": "wifi", "heating": "heating", "coffee": "coffee maker"}
for k, w in KW.items():
    out[f"x_am_{k}"] = am.map(lambda l, w=w: any(w in a for a in l)).astype(int)
desc = n["description"].fillna("")
out["x_desc_len"] = desc.str.len(); out["x_desc_words"] = desc.str.split().str.len().fillna(0)
out["x_host_about_len"] = n["host_about"].fillna("").str.len()
out["x_host_years"] = n["hosts_time_as_host_years"]
out["x_host_listings"] = n["host_listings_count"]
out["x_host_verified"] = (n["host_identity_verified"] == "t").astype(int)
out["x_host_pic"] = (n["host_has_profile_pic"] == "t").astype(int)
out["x_max_nights_log"] = np.log1p(n["maximum_nights"].clip(upper=1125))
out.to_csv(dst, index=False)
print("saved", out.shape, "->", dst); print(out.drop(columns="id").describe().T[["mean", "std", "min", "max"]].round(2).to_string())
