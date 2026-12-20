"""資料清理與特徵工程: new_york_listings_2024.csv -> airbnb_clean.csv
用法: python -I scripts/01_clean.py <input.csv> <output.csv>"""
import sys
import numpy as np, pandas as pd

src, dst = sys.argv[1], sys.argv[2]
df = pd.read_csv(src)
n0 = len(df)

# 1. 偽裝缺值 -> 數值 + 旗標
df["has_rating"] = pd.to_numeric(df["rating"].astype(str).str.strip(), errors="coerce").notna()
df["rating"] = pd.to_numeric(df["rating"].astype(str).str.strip(), errors="coerce")
df["is_studio"] = df["bedrooms"].eq("Studio")
df["bedrooms"] = pd.to_numeric(df["bedrooms"].replace("Studio", 0))
df["baths"] = pd.to_numeric(df["baths"], errors="coerce")
df["baths"] = df["baths"].fillna(df.groupby("room_type")["baths"].transform("median"))  # 13 筆 Not specified
df["last_review"] = pd.to_datetime(df["last_review"])

# 2. 從 name 解析
df["property_type"] = df["name"].str.extract(r"^(.*?) in ")[0].str.strip().str.title()
top = df["property_type"].value_counts().head(8).index
df["property_group"] = df["property_type"].where(df["property_type"].isin(top), "Other")
df["shared_bath"] = df["name"].str.contains("shared bath", case=False)
df["private_bath"] = df["name"].str.contains("private bath", case=False)

# 3. 房東 / 租期 / 執照
df["host_type"] = pd.cut(df["calculated_host_listings_count"], [0, 1, 4, np.inf],
                         labels=["single", "small(2-4)", "professional(5+)"])
df["is_long_term"] = df["minimum_nights"] >= 30
df["license_status"] = np.where(df["license"].eq("No License"), "none",
                         np.where(df["license"].eq("Exempt"), "exempt", "licensed"))

# 4. 時間 / 熱度
ref = df["last_review"].max()
df["days_since_review"] = (ref - df["last_review"]).dt.days
df["booked_days_est"] = 365 - df["availability_365"]          # 粗略訂房天數代理指標
df["recent_active"] = df["number_of_reviews_ltm"] > 0

# 5. 地理: 到 Times Square 的距離 (km, haversine)
def hav(lat, lon, lat0=40.7580, lon0=-73.9855):
    p = np.pi / 180
    a = np.sin((lat - lat0) * p / 2) ** 2 + np.cos(lat * p) * np.cos(lat0 * p) * np.sin((lon - lon0) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))
df["dist_midtown_km"] = hav(df["latitude"], df["longitude"])

# 6. 價格: log 與異常值旗標 (保留資料,由分析端決定是否排除)
df["log_price"] = np.log1p(df["price"])
df["price_per_bed"] = df["price"] / df["beds"]
q1, q3 = df["log_price"].quantile([.25, .75]); iqr = q3 - q1
df["price_outlier"] = (df["log_price"] < q1 - 3 * iqr) | (df["log_price"] > q3 + 3 * iqr) | (df["price"] >= 5000)

df = df.drop(columns=["name", "host_name"])
df.to_csv(dst, index=False)
print(f"rows {n0} -> {len(df)}, cols {df.shape[1]}")
print("price_outlier:", int(df["price_outlier"].sum()), "| has_rating:", round(df["has_rating"].mean(), 3))
print(df["host_type"].value_counts().to_dict())
print(df["property_group"].value_counts().to_dict())
print(df["license_status"].value_counts().to_dict())
print(df[["dist_midtown_km", "price_per_bed", "days_since_review", "booked_days_est"]].describe().round(2).to_string())
