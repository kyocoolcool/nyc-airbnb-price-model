"""基準線: 只用 train 估計,評估 train / valid (test 保留到最後)。
用法: python -I scripts/04_baseline.py <data_split_dir>"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluation import evaluate, report

d = sys.argv[1]
tr, va = pd.read_csv(f"{d}/train.csv"), pd.read_csv(f"{d}/valid.csv")
pd.set_option("display.width", 200)

def const(v):
    return lambda df: np.full(len(df), v)

# 基準 1/2: 全域中位數、平均數
med, mean = tr["price"].median(), tr["price"].mean()
# 基準 3: 全域 log 中位數 (等於中位數,因 log 單調) 略;改用「分組中位數」
keys = ["room_type", "neighbourhood_group"]
gmed = tr.groupby(keys)["price"].median()
def group_median(df):
    idx = pd.MultiIndex.from_frame(df[keys])
    return gmed.reindex(idx).fillna(med).to_numpy()
# 基準 4: 房型 x 社區 中位數 (n>=10 才採用,否則退回房型x行政區)
k2 = ["room_type", "neighbourhood"]
cnt = tr.groupby(k2)["price"].agg(["count", "median"])
cnt = cnt[cnt["count"] >= 10]["median"]
def hood_median(df):
    p = group_median(df)
    h = cnt.reindex(pd.MultiIndex.from_frame(df[k2])).to_numpy()
    return np.where(np.isnan(h), p, h)

models = {
    f"全域中位數 ({med:.0f})": const(med),
    f"全域平均數 ({mean:.0f})": const(mean),
    "房型x行政區 中位數": group_median,
    "房型x社區 中位數(n>=10)": hood_median,
}
res = {}
for name, f in models.items():
    for sp, df in [("train", tr), ("valid", va)]:
        res[(name, sp)] = evaluate(df["price"], f(df))
out = report(res)
print(out.to_string())
print("\n僅 valid:\n", out.xs("valid", level="split").to_string())
print("\ntrain 價格 std:", round(tr["price"].std(), 1), "| valid 價格 std:", round(va["price"].std(), 1))
