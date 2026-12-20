# NYC Airbnb 房東刊登價預測與市場結構分析

資料探勘期末專題報告(草稿)

程式碼與應用:<https://github.com/kyocoolcool/nyc-airbnb-price-model>

線上展示(Streamlit Cloud,閒置會休眠,首次開啟需等待):<https://nyc-airbnb-price-model-zrdr2rkjxx347gbbwhc7jb.streamlit.app>

模型檔下載(Release v1.0.0,含 SHA-256 檢查碼):<https://github.com/kyocoolcool/nyc-airbnb-price-model/releases/tag/v1.0.0>

## 1. 摘要

- **資料**:Kaggle「NYC Airbnb 2024」,20,758 筆房源、22 個欄位,最晚評論日為 2024-01-05。
- **目標**:預測房東的每晚**刊登價**(不是成交價),並用分群與關聯規則描述市場結構。
- **做法**:清理與特徵工程 → EDA → 分群/關聯規則 → 依指定切分(train/valid/test)建立基準線與模型 → 加入外部房源資料 → 以 test 一次性評估。
- **結果**(test,n = 3,111):最佳模型 MAE 54.2 美元、RMSE 130.3、R² 0.557;最佳基準線(房型×社區中位數)在 valid 上 MAE 79.2、R² 0.066。
- **主要限制**:外部特徵來自 2026 年,價格是 2024 年;外部特徵只覆蓋約 52% 的房源,且對沒有外部資料的房源反而略差;test 已被查看多次(見第 8 節)。

## 2. 資料

### 2.1 來源與性質
- 原始檔 `new_york_listings_2024.csv`:20,758 筆、22 欄、無重複 `id`、12,449 位房東。
- `price` 是房源頁面上的**房東刊登價(PO 價)**,不含清潔費、服務費與稅,資料中沒有任何訂單或實際付款資訊。因此結論應解讀為「房東傾向如何定價」,不是「房子值多少錢」。(此判斷依 Inside Airbnb 資料格式,原檔未明說。)
- 欄位完整說明見 `DATA_DICTIONARY.md`。

### 2.2 清理與特徵工程(`scripts/01_clean.py`)
| 問題 | 處理 |
|---|---|
| `rating` 含 "No rating"、"New " | 轉數值,無法轉換者為 NaN(約 18%) |
| `bedrooms` 含 "Studio" | 轉為 0,另加 `is_studio` |
| `baths` 含 "Not specified"(13 筆) | 以各房型中位數補值 |
| `name` 內含房屋類型、衛浴資訊 | 解析出 `property_type`、`shared_bath`、`private_bath` |
| 其他衍生 | `host_type`、`is_long_term`、`license_status`、`dist_midtown_km`(到 Times Square 的 haversine 距離)、`log_price`、`price_outlier` 等 |

極端價格(`price_outlier`,25 筆)只標記不刪除。經實驗,訓練時保留全部列比刪除更好,所以最終保留。

### 2.3 資料切分
使用提供的 `split_ids.csv`:train 14,531、valid 3,111、test 3,111,另有 5 筆不在任何一組。train 的價格標準差為 878.7,valid 僅 195.6,因為 train 仍含 100,000 美元的極端值。

## 3. 探索式分析(EDA)重點
- 價格嚴重右偏,中位數 125 美元、平均 185 美元,因此模型使用 `log1p(price)` 作為目標。
- 價格隨行政區與房型明顯分層(圖:`eda_output/03_price_box.png`);距離 Midtown 越近通常越貴(`04_map.png`)。
- 多數房源 `minimum_nights` 為 30(月租型);`license` 為 `No License` 約 85%,但無法區分違規與免登記。
- 圖表都在 `eda_output/`。

## 4. 分群與關聯規則(`scripts/02_cluster_assoc.py`)

### 4.1 KMeans(K = 5)
| 群 | 筆數 | 價格中位數 | 房東房源數中位數 | 距 Midtown 中位數 | 特徵 |
|---|---|---|---|---|---|
| 0 | 2,230 | 299 | 2 | 8.7 km | 高價 |
| 1 | 7,412 | 113 | 1 | 7.9 km | 一般個人房東 |
| 2 | 6,046 | 108 | 1 | 9.4 km | 一般個人房東 |
| 3 | 2,430 | 100 | 56 | 3.7 km | 專業大房東、靠近市中心 |
| 4 | 2,615 | 160 | 3 | 4.7 km | `minimum_nights` 中位數為 1(短租)、靠近市中心 |

限制:silhouette 約 0.17,群與群之間分得不清楚,只能視為粗略的描述性分群,不宜過度解讀。

### 4.2 Apriori 關聯規則
結果在 `eda_output/association_rules.csv`。較強的規則(lift 約 12–13)例如:
- 曼哈頓 + 整套出租 + 短租 → 免登記(exempt)+ 一般出租單位(confidence 0.73)
- 免登記 + 獨立房間 → 專業房東(5+)+ 短租(confidence 0.75)

這些是描述共現關係,不是因果。

## 5. 評估設計

### 5.1 指標
| 指標 | 單位 | 用途 |
|---|---|---|
| MAE | 美元 | 平均誤差,最易解釋,對極端值不敏感 |
| RMSE | 美元 | 對大錯懲罰重,反映高價房源的預測品質 |
| R² | 無 | 相對於「只猜平均」好多少 |

另外也報告 log 尺度的 `log_MAE`、`log_RMSE`、`log_R²`(百分比誤差的概念)。評估函式見 `scripts/evaluation.py`,預測值先截斷為 ≥ 0。

### 5.2 資料使用紀律
- 參數與模型的選擇**只看 valid**;test 只在最後評估。
- 編碼、特徵等前處理只用 train 學習。
- 目標編碼使用 out-of-fold 版本;先前的 leave-one-out 版本造成洩漏(valid MAE 變差到 64.0),已改用 OOF 並確認沒有進步。

### 5.3 刻意排除的特徵
評論相關欄位(`number_of_reviews`、`reviews_per_month`、`number_of_reviews_ltm`、`rating`、`last_review` 等)是房源上線後才產生的結果,不作為特徵。`host_id` 也不使用。

## 6. 模型與結果

### 6.1 基準線(valid)
| 基準線 | MAE | RMSE | R² |
|---|---|---|---|
| 全域中位數(125) | 92.6 | 201.0 | -0.057 |
| 房型×行政區中位數 | 81.5 | 192.4 | 0.032 |
| 房型×社區中位數(n≥10) | 79.2 | 189.0 | 0.066 |

### 6.2 三個階段的模型
所有模型都用 `log1p(price)` 作目標。LightGBM(隨機搜尋、多種子平均)與 CatBoost 做加權平均。

| 版本 | 特徵 | valid MAE | valid RMSE | valid R² | **test MAE** | **test RMSE** | **test R²** |
|---|---|---|---|---|---|---|---|
| A | 基本特徵(含 `availability_365`) | 54.8 | 138.4 | 0.499 | 54.1 | 136.2 | 0.516 |
| B | 基本特徵(不含 `availability_365`) | 56.0 | 141.3 | 0.478 | 54.6 | 137.6 | 0.506 |
| C | B + 外部房源特徵 | 54.1 | 131.5 | 0.548 | 54.2 | **130.3** | **0.557** |

A 與 B 的差距很小,所以後續版本不使用 `availability_365`(它可能被房東當成封鎖日期,語意不穩定)。作為對照,訓練腳本記錄的 test 基準線為 MAE 79.6、R² 0.079(`results.json` 的 `baseline_test`,我沒有逐一核對它對應哪一種基準線,引用前請確認)。

### 6.3 外部特徵(版本 C)
- 來源:Inside Airbnb 2026-09-14 的 NYC 房源檔,以 `id` 配對,約 52% 配得上;`scripts/08_build_external_features.py` 產生 45 個 `x_*` 特徵(描述長度、設施數量、房東自介長度等)。
- 排除所有未來/結果欄位(價格、評分、superhost、availability、estimated_*)。
- 沒配對到的房源,外部特徵設為 NaN,仍用全部 train 訓練。
- LightGBM 的 gain 重要度顯示外部特徵約占 51%(前幾名為描述長度、設施數量、房東自介長度)。但 gain 偏袒連續型、分裂點多的特徵;以 SHAP(第 6.6 節)衡量,外部特徵只占約 21%,且最重要的外部特徵是可容納人數(`x_accommodates`)。**解讀時以 SHAP 為準。**

### 6.4 test 結果(只評估一次)
| 範圍 | 模型 | MAE | RMSE | R² | log_MAE |
|---|---|---|---|---|---|
| 全部(n=3,111) | **C** | **54.2** | **130.3** | **0.557** | 0.283 |
| | B | 54.6 | 137.6 | 0.506 | 0.284 |
| | A | 54.1 | 136.2 | 0.516 | 0.279 |
| 配對(n=1,637) | **C** | **48.5** | **124.4** | **0.605** | 0.264 |
| | B | 51.8 | 141.6 | 0.488 | 0.277 |
| 未配對(n=1,474) | C | 60.5 | 136.6 | 0.500 | 0.304 |
| | B | **57.8** | **132.9** | **0.527** | 0.291 |

### 6.5 解讀
1. 整體 MAE 幾乎沒變(54.6 → 54.2,在雜訊範圍),但 RMSE 與 R² 明顯改善,表示大錯變少,主要是高價房源預測得比較好。
2. 外部特徵的好處集中在有配對的房源:MAE 降 3.4、R² 從 0.488 升到 0.605。
3. 沒配對的房源反而變差(MAE 57.8 → 60.5)。原因未驗證;推測是模型依賴外部特徵,遇到缺值時失去資訊,且「有沒有配對」本身就帶有訊息。
4. 與 test 基準線(MAE 79.6)相比,MAE 降低約 32%。這是模型有學到東西的證據,但絕對誤差仍大:美元尺度 R² 約 0.56,代表仍有近一半價格變異沒被解釋。
5. 高價房源仍被系統性低估(從預測對實際圖可見),這也是 RMSE 偏高的原因。

### 6.6 SHAP 分析(模型解釋)
- **設定**:版本 C 的 LightGBM(3 個種子平均),用 **valid** 抽樣 2,500 筆(不使用 test)。SHAP 值在 `log1p(價格)` 尺度上,`exp(SHAP)` 可視為價格倍率。腳本 `scripts/11_shap.py`,輸出在 `shap_output/`。
- **重要度**(平均絕對 SHAP 占比):

| 特徵 | 占比 | 平均影響 | 方向 |
|---|---|---|---|
| `shared_bath` | 12.1% | 約 ±15% | 共用衛浴 → 較低(約 −0.2) |
| `room_type` | 11.5% | 約 ±14% | 整套 +11%;獨立房間 −14%;合租 −15% |
| `bedrooms` | 8.8% | 約 ±10% | 越多越貴 |
| `dist_midtown_km` | 8.1% | 約 ±9% | 越近越貴 |
| `longitude` | 7.3% | 約 ±9% | 越偏東越便宜 |
| `calculated_host_listings_count` | 5.8% | 約 ±7% | 房源數高(專業房東)→ 較低,最多約 −0.4 |
| `x_accommodates`(外部特徵最高) | 2.8% | 約 ±3% | 可容納人數越多越貴 |

  基本特徵合計 79%,外部特徵合計 21%。
- **臥室、床、衛浴、可容納人數**:高值時影響很大,最高約 +0.5 到 +1.0(價格 1.6 到 2.7 倍)。
- **屋型**:Hotel 約 +33%、Boutique Hotel 約 +27%、Loft、Condo、Townhouse 約 +6% 到 +11%、Rental Unit 約 −4%。
- **行政區**:控制其他條件後影響很小(±4% 以內),差異大多已被距離、經度與房型解釋。
- **設施(有 vs 無)**:嬰兒床 +9%;熱水浴缸、音響、壁爐、免費停車約 +5%;洗衣機約 +4%;允許長住(`x_am_long_term`)約 −4%。效果小,部分設施樣本很少(泳池僅 34 筆)。
- **gain 與 SHAP 的差異**:前者給外部特徵 51%,後者 21%。我推測是 gain 偏向分裂點多的連續特徵,另外約 48% 的房源沒有外部特徵,其外部特徵 SHAP 接近 0;此推測未另外驗證。
- **解讀限制**:SHAP 說明模型如何預測,不是因果。例如「有嬰兒床 +9%」更可能反映「適合家庭的大房子」,不代表加裝嬰兒床就能漲價。`shared_bath` 與 `room_type` 高度相關,兩者貢獻有重疊。結果來自 2,500 筆抽樣,有抽樣誤差。

## 7. 應用與驗證

兩個應用:**定價參考區間**與**異常定價篩查**,共用同一組殘差。所有結果都建立在「刊登價」上,不能直接推論為成交價或收益。

**各應用使用的模型一覽**

| 應用 | 使用的模型 | 說明 |
|---|---|---|
| 輸入房源 | 模型 B(LightGBM,15 個取平均) | 手動輸入無法填 2026 年外部特徵,只能用基本資料 |
| 以房源 ID 查詢 | 有外部資料用模型 C(LightGBM 0.8 + CatBoost 0.2);無外部資料用模型 B | 依是否有 `x_accommodates` 路由,約 52% 的房源有外部資料 |
| 預測區間 | 同上預測模型,加 valid 殘差校準 | split conformal,殘差在 log 空間,依預測價格分 5 個區間;校準檔 `app_output/interval_calib.json` |
| 異常排名 | 另訓一組 LightGBM(沿用模型 C 第一組 LGB 的參數) | 依 host_id 做 GroupKFold(5),對全部 20,758 筆算 out-of-fold 預測,不使用 A、B、C 的既有模型檔 |
| 單筆 SHAP(介面) | LightGBM 的 `pred_contrib`,對所有 LGB 模型取平均 | 不含 CatBoost,故模型 C 的解釋與實際預測略有出入 |

模型 A(含 availability)不用於任何應用。

### 7.1 定價參考區間(`scripts/12_interval.py`)
- **路由**:有外部特徵的房源用模型 C,其餘用模型 B。路由只依 valid 決定:valid MAE 53.81(路由)對 54.11(全用 C);valid R² 則是 0.544 對 0.548。差距很小,MAE 的改善不大,不宜過度宣稱。
- **區間**:用 valid 的 log 尺度殘差做 split conformal,依預測價分成 5 箱,各箱取殘差分位數(80%:q10–q90;90%:q5–q95)。區間換回美元後是「乘以倍率」,高價房自然較寬。
- **路由後 test 成績**:MAE 52.9、RMSE 128.5、R² 0.569。

| test 範圍 | n | 80% 區間涵蓋率 | 90% 區間涵蓋率 | 80% 區間中位寬度 |
|---|---|---|---|---|
| 全部 | 3,111 | 79.2% | 90.4% | 112 美元 |
| 有外部資料 | 1,637 | 80.4% | 92.0% | 111 美元 |
| 無外部資料 | 1,474 | 78.0% | 88.6% | 113 美元 |
| Entire home/apt | 1,756 | 82.4% | 92.4% | 176 美元 |
| Private room | 1,311 | 75.7% | 88.2% | 84 美元 |

- 整體涵蓋率與名目水準接近(79.2% 對 80%,90.4% 對 90%)。
- 依預測價分箱比單一全域分位數更均勻:全域區間在高價兩箱只涵蓋 74% 與 76%(名目 80%),分箱後為 79% 與 80%。
- **區間很寬**:80% 區間的中位寬度約等於預測價本身(相對寬度約 1.0)。它適合當「合理範圍」,不是精確估價。
- Private room 涵蓋不足(75.7%);Shared room(n=33)、Hotel room(n=11)樣本太少,不能下結論。

### 7.2 異常定價篩查(`scripts/13_anomaly.py`)
- **做法**:以房東分組的 5 折交叉驗證,為全部 20,758 筆房源取得「樣本外」預測(固定超參數,單一 LightGBM,不用 test 專屬的調整)。再用各預測價箱的殘差尺度標準化成 score,超出 90% 區間視為標記,|score| > 3 視為嚴重。每筆附 SHAP 前 3 項原因。
- **標記率**:依校準設計,每個價箱都剛好約 10%,所以這個數字**本身不是結果**,有意義的是排名與下面的驗證。嚴重偏離共 282 筆(1.36%)。
- **既有極端值**:25 筆 `price_outlier` 中,23 筆被標記、20 筆被判為嚴重。
- **注入測試**(隨機抽 500 筆竄改價格,看排名前 5% 能找回多少):

| 竄改 | 找回率 |
|---|---|
| ×10 / ÷10 | 100% / 99% |
| ×5 / ÷5 | 92% / 91% |
| ×3 / ÷3 | 64% / 66% |
| ×2 / ÷2 | 26% / 33% |

  差 10 倍幾乎全部找得到,差 2 倍只找回約三成。**細微的定價偏差無法可靠偵測**。
- **排名前列的案例**:多為 100,000、10,000 美元級的天價,以及價格只有 10 美元的房源。資料沒有「異常」的真實標籤,所以無法計算精準率;前 25 名我只看了房型、價格、預測與原因,沒有逐筆人工查證,報告中不宜宣稱已人工驗證。
- 這個交叉驗證版本的整體 OOF MAE 為 77.1(含 100,000 美元的極端值),中位數絕對誤差 30.8;它與第 6 節的 test 成績不能直接比較。

### 7.3 介面
- **Streamlit 互動版**(`app/streamlit_app.py`),執行:`~/.venvs/airbnb/bin/streamlit run app/streamlit_app.py`。四個分頁:
  1. **輸入房源**:填行政區、社區、房型、屋型、臥室/床/衛浴、最短入住、房東房源數、登記狀態,可選填自己的刊登價。系統自動算出距離、房東類型、長租型等衍生欄位,用模型 B 預測,顯示參考價、80%/90% 區間、與你的刊登價比較的判讀、SHAP 原因。
  2. **以房源 ID 查詢**:輸入資料集中的房源 ID,有 2026 年外部資料者用模型 C。若該房源在訓練集內會顯示警告(結果偏樂觀)。
  3. **異常排名**:前 300 名,可依方向、嚴重程度、房型篩選。
  4. **模型與限制**。
- **畫面截圖**(`report_assets/`;以下為示範輸入,範例房源為 test 切分中依條件挑出的第一筆,不代表整體表現):

  **① 輸入房源**(模型 B,輸入基本資料)

  ![輸入房源](report_assets/streamlit_1_input.jpg)

  **② 預測結果**:參考價 $138、80% 區間 $94–$214;輸入刊登價 $320 超出 90% 區間,系統給出「明顯高於」的判讀,下方為 SHAP 原因(橘色推高、藍色壓低)。

  ![預測結果](report_assets/streamlit_2_result.jpg)

  **③ 以房源 ID 查詢**(模型 C;房源 3840324,test 切分,有外部資料):刊登價 $120 在 80% 區間外、90% 區間內,判讀為偏低但仍屬合理。

  ![以房源 ID 查詢](report_assets/streamlit_4_id_lookup.jpg)

  **④ 異常排名**:前 300 名,可依方向、嚴重程度、房型篩選。

  ![異常排名](report_assets/streamlit_3_anomaly.jpg)

- **Live demo(已部署於 Streamlit Community Cloud)**:<https://nyc-airbnb-price-model-zrdr2rkjxx347gbbwhc7jb.streamlit.app>。以下兩張取自線上版(深色主題;房源 3840324,與 ③ 為同一筆),結果與本機相同:模型 C、參考價 $201、80% 區間 $121–$338、90% 區間 $105–$409,刊登價 $120 判讀為偏低但仍屬合理。

  ![Live demo:以房源 ID 查詢](report_assets/live_demo_1_top.jpg)

  ![Live demo:SHAP 原因](report_assets/live_demo_2_shap.jpg)

- **是否接模型**:
  - **Streamlit 版即時呼叫模型**:啟動時以 `joblib` 載入模型 B(`models_no_avail/`)與模型 C(`models_external/`);使用者送出輸入後,由 `scripts/pricing.py` 的 `prep`、`predict_log`、`predict_routed` 做特徵前處理、預測與路由。SHAP 以 LightGBM 的 `pred_contrib=True` 同步計算,區間以 `app_output/interval_calib.json` 的校準值換算。輸入不同房源,結果會隨之改變。
  - **異常排名分頁不是即時計算**:讀取 `scripts/13_anomaly.py` 事先產生的 `app_output/anomaly_ranking.csv`(out-of-fold 結果)。
  - **靜態 HTML 版沒有接模型**:資料是 `scripts/14_export_ui_data.py` 預先算好並寫入頁面的樣本,只能切換樣本,不能輸入新資料。
- **限制**:手動輸入只能用基本資料(外部特徵無法手動填);SHAP 使用 LightGBM 內建的 TreeSHAP(`pred_contrib`),對全部 LightGBM 模型取平均,與第 6.6 節同法,但此處只解釋 LightGBM 部分(模型 C 的 CatBoost 成分不含在內)。
- **靜態版**(`app/index.html`):不需要伺服器,資料來自已算好的結果(40 筆 test 隨機抽樣房源與前 120 名異常)。重新產生:`scripts/14_export_ui_data.py` 輸出 `app_output/ui_data.json`,填入 `app/template.html` 的 `__DATA__`。
- 煙霧測試:`scripts/15_test_app.py`(以 Streamlit AppTest 跑三種輸入情境,無例外)。

### 7.4 其他應用
- **市場結構描述**:專業房東、短租房源、免登記房源的分布(第 4 節)與 SHAP 解釋(第 6.6 節)。

## 8. 限制與誠實聲明
1. **刊登價不是成交價**:沒有任何成交資訊。
2. **時間不一致**:外部特徵是 2026 年快照,價格是 2024 年;描述、設施可能已被房東改過。
3. **存活者偏誤**:能配對到 2026 的房源是持續營運到 2026 的房源,不代表全部 2024 年房源。
4. **覆蓋不均**:約 48% 房源沒有外部特徵,且模型在這群上略差。
5. **房東重疊**:train 與 test 約 47–49% 的房東相同,分數可能略偏樂觀。
6. **test 已被查看多次**:A、B、C 三個版本都在 test 上評估過。雖然每次是為了比較而非挑選模型,test 已不算完全乾淨的最終成績;選擇一律依據 valid。
7. **極端值**:train 含 100,000 美元的房源與 12 筆 ≥ 5,000 的房源,影響 RMSE 與線性模型。
8. **分群品質低**:silhouette 約 0.17。

## 9. 後續工作
- 向 Inside Airbnb 申請 2024-01 的歷史快照,消除時間不一致與配對問題(需由使用者提出申請)。
- 以房東分組(group split)重新評估,檢查房東重疊造成的樂觀偏差。

## 10. 檔案對照
完整程式碼、Streamlit 應用與安裝說明:<https://github.com/kyocoolcool/nyc-airbnb-price-model>(模型檔以 Git LFS 儲存,clone 前請先安裝 `git-lfs`)。不使用 LFS 時,可從 [Release v1.0.0](https://github.com/kyocoolcool/nyc-airbnb-price-model/releases/tag/v1.0.0) 下載模型 B、C 並放到 `models_no_avail/`、`models_external/`(檔名對照見 README)。

| 路徑 | 內容 |
|---|---|
| `DATA_DICTIONARY.md` | 欄位說明 |
| `scripts/01_clean.py` | 清理與特徵工程 |
| `scripts/02_cluster_assoc.py` | 分群與關聯規則 |
| `scripts/03_apply_split.py` | 套用切分,產生 `data_split/` |
| `scripts/evaluation.py` | MAE / RMSE / R² 評估函式 |
| `scripts/04_baseline.py` | 基準線 |
| `scripts/05_train.py` | 版本 A、B 訓練 |
| `scripts/07_feature_experiment_oof.py` | OOF 特徵實驗(06 為洩漏版,僅供對照) |
| `scripts/08_build_external_features.py`、`10_train_external.py` | 外部特徵與版本 C |
| `scripts/11_shap.py`、`shap_output/` | SHAP 分析(圖與 CSV) |
| `scripts/pricing.py`、`12_interval.py`、`13_anomaly.py`、`14_export_ui_data.py`、`app_output/` | 路由、預測區間、異常篩查、UI 資料 |
| `app/streamlit_app.py` | Streamlit 互動介面 |
| `app/index.html` | 靜態介面原型 |
| `scripts/15_test_app.py` | 介面煙霧測試 |
| `models/`、`models_no_avail/`、`models_external/` | 模型、`results.json`、test 預測、特徵重要度圖 |
