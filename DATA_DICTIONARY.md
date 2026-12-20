# NYC Airbnb Listings 2024 — 欄位說明

- 原始檔:`new_york_listings_2024.csv`(20,758 筆、22 欄,無缺值、無重複 `id`)
- 清理後:`airbnb_clean.csv`(20,758 筆、36 欄,由 `scripts/01_clean.py` 產生)
- 資料時間點:最晚評論日為 2024-01-05

## 1. 原始欄位(22 個)

| 欄位 | 型別 | 含義 | 備註 |
|---|---|---|---|
| `id` | int | 房源唯一編號 | 不重複 |
| `name` | text | 房源標題,格式「房屋類型 in 地點 · 評分 · 臥室 · 床 · 衛浴」 | 清理後刪除,資訊已解析為其他欄位 |
| `host_id` | int | 房東編號 | 共 12,449 位房東 |
| `host_name` | text | 房東名稱 | 清理後刪除 |
| `neighbourhood_group` | category | 行政區 | Manhattan、Brooklyn、Queens、Bronx、Staten Island |
| `neighbourhood` | category | 社區 | 共 221 個 |
| `latitude` / `longitude` | float | 房源經緯度 | 平台會做小幅位置模糊,非精確地址(依 Inside Airbnb 慣例,未經原檔證實) |
| `room_type` | category | 房型 | Entire home/apt、Private room、Shared room、Hotel room |
| `price` | float | 每晚掛牌價 | 單位推測為美元(原檔未註明);中位數 125,最大 100,000 |
| `minimum_nights` | int | 最短入住晚數 | 多數為 30(月租型) |
| `number_of_reviews` | int | 累計評論數 | |
| `last_review` | date(字串) | 最後一則評論日期 | 範圍 2011-12 至 2024-01 |
| `reviews_per_month` | float | 平均每月評論數 | |
| `calculated_host_listings_count` | int | 該房東在平台上的房源數 | 判斷專業房東的依據 |
| `availability_365` | int | 未來 365 天內開放預訂的天數 | 低值不一定代表熱門,也可能是房東封鎖日期 |
| `number_of_reviews_ltm` | int | 過去 12 個月評論數 | ltm = last twelve months |
| `license` | text | 短租登記號碼,或 `No License` / `Exempt` | `No License` 約 85%;不代表一定違法 |
| `rating` | text | 平均評分(滿分 5) | 含 `No rating`(3,593 筆)、`New `(159 筆),值尾端有空白 |
| `bedrooms` | text | 臥室數 | 含 `Studio` |
| `beds` | int | 床數 | |
| `baths` | text | 衛浴數 | 含 `Not specified`(13 筆) |

## 2. 清理後型別變更

| 欄位 | 處理方式 |
|---|---|
| `rating` | 去空白後轉數值,"No rating" / "New" 變 NaN(缺 3,752 筆,約 18%) |
| `bedrooms` | `Studio` 轉為 0 |
| `baths` | 轉數值,13 筆 `Not specified` 以各房型中位數補值 |
| `last_review` | 轉為日期 |

## 3. 衍生欄位(16 個)

| 欄位 | 定義 |
|---|---|
| `has_rating` | `rating` 是否為數值 |
| `is_studio` | 原 `bedrooms` 是否為 Studio |
| `property_type` | 從 `name` 取「X in」的 X,如 Rental Unit、Home、Condo |
| `property_group` | 前 8 大 `property_type`,其餘為 Other |
| `shared_bath` / `private_bath` | `name` 是否含 "shared bath" / "private bath" |
| `host_type` | `calculated_host_listings_count` 分組:single(1)、small(2–4)、professional(5+) |
| `is_long_term` | `minimum_nights` ≥ 30 |
| `license_status` | none(No License)、exempt(Exempt)、licensed(有登記號碼) |
| `days_since_review` | 最晚評論日(2024-01-05)減 `last_review` 的天數 |
| `booked_days_est` | 365 − `availability_365`,粗略的訂房天數代理指標 |
| `recent_active` | `number_of_reviews_ltm` > 0 |
| `dist_midtown_km` | 到 Times Square(40.7580, −73.9855)的 haversine 距離,公里 |
| `log_price` | log(1 + `price`) |
| `price_per_bed` | `price` / `beds` |
| `price_outlier` | log 價格超出 IQR 的 3 倍範圍,或 `price` ≥ 5000;共 25 筆,僅標記未刪除 |

## 4. 使用注意事項

### 價格的性質:房東刊登價,不是成交價

- `price` 是房源頁面上顯示的每晚價格,即房東自行設定的刊登價(PO 價)。資料取自公開房源頁面,沒有任何訂單、實際付款、折扣或訂房晚數欄位。(依 Inside Airbnb 的資料格式判斷,原檔未明說,請對照 Kaggle 頁面說明。)
- 刊登價可能高於或低於實際成交價:房東可能定價偏高而無人訂,也可能在長住或淡季給折扣。
- 為單晚基準價,不含清潔費、服務費與稅,也看不出週末或旺季浮動。
- 無法區分有人訂與沒人訂:定價 500 美元但半年未訂出的房源,與定價 100 美元天天客滿的房源,在資料中都只是一筆價格。
- 極端值(如 100,000 美元)很可能是設定錯誤或刻意設高以封鎖訂單,成交資料中不太會出現。
- 報告用語建議寫「刊登價」或「房東定價」,避免寫成「房價」或「成交價」;價格預測的結論應解讀為「房東傾向如何定價」,而非「房子值多少錢」。
- 若想貼近市場可接受的價格,可只分析近期有評論的房源(`recent_active`),但這僅是間接代理,不等於成交價。

### 其他注意事項

- **資料洩漏**:做價格預測時,`number_of_reviews`、`reviews_per_month`、`number_of_reviews_ltm`、`rating`、`last_review`、`days_since_review`、`recent_active` 是房源上線後才產生的結果,不宜作為特徵。
- **價格是掛牌價**,不是成交價。
- **`booked_days_est` 只是近似值**,無法區分「被訂走」與「房東封鎖」。
- **`price_per_bed` 有極端值**(最大 100,000),使用前建議排除 `price_outlier`。
- **`license_status = none`** 無法區分違規與免登記。
