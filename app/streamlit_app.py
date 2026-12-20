"""NYC 房源刊登價參考與異常篩查 (Streamlit)。執行: ~/.venvs/airbnb/bin/streamlit run app/streamlit_app.py"""
import sys, json, math
from pathlib import Path
import altair as alt, numpy as np, pandas as pd, streamlit as st
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts")); import pricing as P

st.set_page_config(page_title="刊登價參考與異常篩查", page_icon="🏙️", layout="wide")
FN = {"shared_bath": "共用衛浴", "private_bath": "私人衛浴", "room_type": "房型", "bedrooms": "臥室數", "beds": "床數", "baths": "衛浴數", "dist_midtown_km": "距 Midtown(km)", "longitude": "經度", "latitude": "緯度",
      "calculated_host_listings_count": "房東房源數", "property_type": "屋型", "neighbourhood": "社區", "neighbourhood_group": "行政區", "license_status": "登記狀態", "host_type": "房東類型",
      "minimum_nights": "最短入住晚數", "is_studio": "Studio", "is_long_term": "長租型", "x_accommodates": "可容納人數", "x_n_amenities": "設施數量", "x_host_years": "房東年資", "x_host_listings": "房東房源(2026)"}
fn = lambda f: FN.get(f, "設施:" + f[5:] if f.startswith("x_am_") else f)

@st.cache_resource(show_spinner="載入模型…(首次若需從 GitHub Release 下載,約需數十秒到數分鐘)")
def load():
    MB, MC = P.load(ROOT / "models_no_avail"), P.load(ROOT / "models_external")
    calib = json.load(open(ROOT / "app_output" / "interval_calib.json"))
    return MB, MC, calib

@st.cache_data
def tables():
    d = pd.read_csv(ROOT / "airbnb_clean.csv"); ext = pd.read_csv(ROOT / "external" / "features_2026.csv")
    geo = d.groupby("neighbourhood").agg(group=("neighbourhood_group", "first"), lat=("latitude", "median"), lon=("longitude", "median"), n=("id", "size")).reset_index()
    sp = pd.read_csv(ROOT / "split_ids.csv", encoding="utf-8-sig")
    return d, ext, geo, sp
@st.cache_data
def anomalies():
    import re
    A = pd.read_csv(ROOT / "app_output" / "anomaly_ranking.csv")
    for c in ("reason1", "reason2", "reason3"): A[c] = A[c].astype(str).map(lambda t: re.sub(r"(\d+\.\d{2})\d+", r"\1", t))   # 長小數四捨五入顯示
    return A

def hav(lat, lon):
    la1, lo1, la2, lo2 = map(math.radians, (lat, lon, 40.7580, -73.9855)); a = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))

def predict(row: pd.DataFrame, use_ext: bool):
    MB, MC, calib = load(); M = MC if use_ext else MB
    z = float(P.predict_log(row, M)[0]); X = P.prep(row, M)
    sv = np.mean([m.predict(X, pred_contrib=True)[0][:-1] for m in M["lgb_models"]], 0)   # LightGBM 內建 TreeSHAP,免建解釋器
    o =np.argsort(-np.abs(sv))[:6]
    why = [(M["features"][j], X.iloc[0, j], (math.exp(sv[j]) - 1) * 100) for j in o]
    lo80, hi80 = (a[0] for a in P.interval(np.array([z]), calib, "80")); lo90, hi90 = (a[0] for a in P.interval(np.array([z]), calib, "90"))
    return dict(pred=math.expm1(max(z, 0)), lo80=lo80, hi80=hi80, lo90=lo90, hi90=hi90, why=why, model="C(含外部資料)" if use_ext else "B(僅基本資料)")

usd = lambda v: f"${v:,.0f}"
def band(r, price=None):
    lo = min(r["lo90"], price or r["lo90"]) * .85; hi = max(r["hi90"], price or r["hi90"]) * 1.08; p = lambda v: (v - lo) / (hi - lo) * 100
    m = f'<div style="position:absolute;left:{p(price):.1f}%;top:6px;width:3px;height:34px;background:#e11d48"></div><div style="position:absolute;left:{p(price):.1f}%;top:-18px;transform:translateX(-50%);font-size:12px;font-weight:600;color:#e11d48;white-space:nowrap">你的價格 {usd(price)}</div>' if price else ""
    st.markdown(f'''<div style="position:relative;height:56px;margin:28px 8px 4px"><div style="position:absolute;left:{p(r["lo90"]):.1f}%;width:{p(r["hi90"])-p(r["lo90"]):.1f}%;top:18px;height:12px;border-radius:6px;background:#cfe8e5"></div>
<div style="position:absolute;left:{p(r["lo80"]):.1f}%;width:{p(r["hi80"])-p(r["lo80"]):.1f}%;top:18px;height:12px;border-radius:6px;background:#2f9e94"></div>{m}
<div style="position:absolute;left:{p(r["lo80"]):.1f}%;top:34px;font-size:11px;transform:translateX(-50%)">{usd(r["lo80"])}</div><div style="position:absolute;left:{p(r["hi80"]):.1f}%;top:34px;font-size:11px;transform:translateX(-50%)">{usd(r["hi80"])}</div></div>
<div style="font-size:12px;opacity:.7;margin-left:8px">深色 = 80% 區間 · 淺色 = 90% 區間({usd(r["lo90"])} – {usd(r["hi90"])})</div>''', unsafe_allow_html=True)

def show(r, price=None):
    c1, c2 = st.columns([1, 2]); c1.metric("參考刊登價", usd(r["pred"])); c1.caption(f"模型 {r['model']}")
    with c2: band(r, price)
    if price:
        if r["lo80"] <= price <= r["hi80"]: st.success("刊登價落在 80% 區間內,與相似房源的定價一致。")
        elif r["lo90"] <= price <= r["hi90"]: st.warning(f"刊登價在 80% 區間外、90% 區間內:{'偏高' if price > r['hi80'] else '偏低'},仍屬合理範圍。")
        else: st.error(f"刊登價超出 90% 區間:{'明顯高於' if price > r['hi90'] else '明顯低於'}相似房源,建議人工檢視。倍數約 {price / r['pred']:.2f}×。")
    st.markdown("**模型為什麼預測這個價**(SHAP,相對基準的上升/下降,非因果)")
    ch = pd.DataFrame({"特徵": [f"{fn(f)} = {round(v, 2) if isinstance(v, (float, np.floating)) else v}" for f, v, _ in r["why"]], "影響 %": [round(p, 1) for *_, p in r["why"]]})
    ch["方向"] = np.where(ch["影響 %"] >= 0, "推高價格", "壓低價格")
    chart = alt.Chart(ch).mark_bar().encode(
        y=alt.Y("特徵:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)), x=alt.X("影響 %:Q", title="對預測價的影響(%)"),
        color=alt.Color("方向:N", scale=alt.Scale(domain=["推高價格", "壓低價格"], range=["#e8590c", "#1c7ed6"]), legend=alt.Legend(orient="top", title=None)),
        tooltip=["特徵", "影響 %", "方向"]).properties(height=alt.Step(34))
    st.altair_chart(chart, width="stretch")

st.title("🏙️ NYC 房源刊登價參考與異常篩查")
st.caption("刊登價 ≠ 成交價:結果代表「類似房源的房東通常怎麼定價」,不是房子的價值。")
d, ext, geo, sp = tables(); MB, MC, calib = load()
t1, t2, t3, t4 = st.tabs(["✍️ 輸入房源", "🔎 以房源 ID 查詢", "🚨 異常排名", "ℹ️ 模型與限制"])

with t1:
    st.write("輸入基本資料,使用**模型 B(僅基本資料)**。外部資料(2026 年設施與文案)無法手動輸入,請改用「以房源 ID 查詢」。")
    a, b, c = st.columns(3)
    with a:
        grp = st.selectbox("行政區", sorted(geo.group.unique()), index=1); hoods = geo[geo.group == grp].sort_values("n", ascending=False).neighbourhood.tolist()
        hood = st.selectbox("社區", hoods); g = geo[geo.neighbourhood == hood].iloc[0]
        lat = st.number_input("緯度", value=float(round(g.lat, 5)), format="%.5f", key=f"lat{hood}"); lon = st.number_input("經度", value=float(round(g.lon, 5)), format="%.5f", key=f"lon{hood}")
        st.caption(f"距 Times Square 約 {hav(lat, lon):.1f} km")
    with b:
        room = st.selectbox("房型", MB["cats"]["room_type"], index=0); ptype = st.selectbox("屋型", MB["cats"]["property_type"], index=MB["cats"]["property_type"].index("Rental Unit"))
        bed = st.number_input("臥室數(Studio 填 0)", 0, 10, 1); beds = st.number_input("床數", 0, 20, 1); baths = st.number_input("衛浴數", 0.0, 10.0, 1.0, 0.5)
        bath_t = st.radio("衛浴類型", ["未註明", "共用", "私人"], horizontal=True)
    with c:
        mn = st.number_input("最短入住晚數", 1, 365, 30); hl = st.number_input("房東在平台上的房源數", 1, 500, 1)
        lic = st.selectbox("登記狀態", ["none", "exempt", "licensed"], format_func=lambda v: {"none": "無登記", "exempt": "免登記", "licensed": "有登記號碼"}[v])
        price = st.number_input("你的刊登價(選填,0 = 不比較)", 0, 100000, 0)
    row = pd.DataFrame([dict(latitude=lat, longitude=lon, dist_midtown_km=hav(lat, lon), minimum_nights=mn, calculated_host_listings_count=hl, bedrooms=bed, beds=beds, baths=baths, is_studio=bed == 0,
        shared_bath=bath_t == "共用", private_bath=bath_t == "私人", is_long_term=mn >= 30, room_type=room, neighbourhood_group=grp, neighbourhood=hood, property_type=ptype,
        host_type="single" if hl == 1 else "small(2-4)" if hl <= 4 else "professional(5+)", license_status=lic)])
    show(predict(row, False), price or None)

with t2:
    st.write("輸入資料集中的房源 ID,系統會用該房源的完整資料(有 2026 年外部資料者用**模型 C**)。")
    lid = st.number_input("房源 ID", value=int(d.id.iloc[0]), step=1, format="%d")
    hit = d[d.id == lid]
    if hit.empty: st.info("找不到這個 ID。可從「異常排名」分頁複製 ID 試試。")
    else:
        r0 = hit.merge(ext, on="id", how="left"); has = bool(r0[P.EXT_KEY].notna().iloc[0]); s = sp[sp.id == lid].split
        s = s.iloc[0] if len(s) else "未分組"
        st.write(f"**{r0.neighbourhood.iloc[0]}**,{r0.room_type.iloc[0]},{r0.bedrooms.iloc[0]} 臥 · 資料切分:`{s}` · 外部資料:{'有' if has else '無'}")
        if s == "train": st.warning("此房源在訓練集內,模型已看過它的價格,結果會偏樂觀。建議挑 valid/test 的房源示範。")
        show(predict(r0, has), float(r0.price.iloc[0]))

with t3:
    A = anomalies(); st.write("依偏離程度排序的前 300 名(全部 20,758 筆以房東分組交叉驗證取得樣本外預測)。")
    f1, f2, f3 = st.columns(3); dr = f1.radio("方向", ["全部", "定價偏高", "定價偏低"], horizontal=True); sv_ = f2.checkbox("只看嚴重(|score| > 3)"); rt = f3.multiselect("房型", sorted(A.room_type.unique()))
    X = A.copy()
    if dr == "定價偏高": X = X[X.score > 0]
    if dr == "定價偏低": X = X[X.score < 0]
    if sv_: X = X[X.severe]
    if rt: X = X[X.room_type.isin(rt)]
    X = X.assign(倍數=(X.price / X.pred).round(2))[["id", "neighbourhood", "room_type", "bedrooms", "price", "pred", "倍數", "score", "direction", "reason1", "reason2", "reason3"]]
    st.dataframe(X.rename(columns={"neighbourhood": "社區", "room_type": "房型", "bedrooms": "臥室", "price": "刊登價", "pred": "預測", "direction": "方向", "reason1": "原因1", "reason2": "原因2", "reason3": "原因3"}), hide_index=True, width="stretch", height=480)
    st.caption("注入測試:竄改 10 倍找回約 100%,5 倍約 92%,3 倍約 65%,2 倍只有約 30%。資料沒有真實異常標籤,所以沒有精準率。")

with t4:
    st.markdown("""**測試成績(路由後,test n=3,111)**:MAE 52.9、RMSE 128.5、R² 0.569。
80% 區間涵蓋 79.2%、90% 區間涵蓋 90.4%;80% 區間中位寬度約 112 美元(約等於預測價本身)。

**限制**
- 刊登價不是成交價;沒有訂單、折扣、入住資訊。
- 區間很寬,是參考範圍而不是估價;Private room 涵蓋率只有 75.7%。
- 外部特徵來自 2026 年,價格是 2024 年,且只覆蓋約一半房源。
- 訓練與測試約一半房東重疊,新房東上的表現可能略差。
- 高價房源被低估;細微(約 2 倍)的定價偏差無法可靠偵測。
- 手動輸入只能使用基本資料(模型 B)。""")
