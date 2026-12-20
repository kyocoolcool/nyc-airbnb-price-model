# NYC Airbnb 房東刊登價預測與應用

[![Live demo](https://img.shields.io/badge/demo-Streamlit%20Cloud-ff4b4b.svg)](https://nyc-airbnb-price-model-zrdr2rkjxx347gbbwhc7jb.streamlit.app)
[![License: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Data: CC BY-SA 4.0](https://img.shields.io/badge/data-CC%20BY--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-sa/4.0/)
[![Release](https://img.shields.io/github/v/release/kyocoolcool/nyc-airbnb-price-model)](https://github.com/kyocoolcool/nyc-airbnb-price-model/releases)
![Python](https://img.shields.io/badge/python-3.14%20(tested)-blue.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-brightgreen.svg)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2-yellow.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-ff4b4b.svg)

UTaipei 資料探勘期末專案。以 Kaggle NYC Airbnb 2024 房源資料預測**房東刊登價**(不是成交價),並做成兩個應用:

1. **定價參考區間**:給出參考價與 80% / 90% 區間(split conformal)。
2. **異常定價篩查**:找出刊登價明顯偏離預測的房源。

完整分析、結果與限制請見 [REPORT.md](REPORT.md)。

## 結果摘要(test)
| 模型 | MAE | RMSE | R² |
|---|---|---|---|
| B:基本特徵 | 54.6 | 137.6 | 0.506 |
| C:B + 外部特徵 | 54.2 | 130.3 | 0.557 |

預測區間在 test 上的實際覆蓋率:80% 區間 79.2%、90% 區間 90.4%。

## 應用畫面(Streamlit)
以下為示範輸入;ID 查詢的範例房源是 test 切分中依條件挑出的第一筆,不代表整體表現。

**輸入房源**(模型 B)

![輸入房源](report_assets/streamlit_1_input.jpg)

**預測結果**:參考價 $138、80% 區間 $94–$214;輸入刊登價 $320 超出 90% 區間,判讀為「明顯高於」,下方為 SHAP 原因(橘色推高、藍色壓低)。

![預測結果](report_assets/streamlit_2_result.jpg)

**以房源 ID 查詢**(模型 C;房源 3840324,有外部資料):刊登價 $120 在 80% 區間外、90% 區間內,判讀為偏低但仍屬合理。

![以房源 ID 查詢](report_assets/streamlit_4_id_lookup.jpg)

**異常排名**:前 300 名,可依方向、嚴重程度、房型篩選。

![異常排名](report_assets/streamlit_3_anomaly.jpg)

## 專案結構
```
app/               Streamlit 互動版(streamlit_app.py)與靜態 HTML 版(index.html)
scripts/           01–15 依序為清理、分群、切分、基準線、訓練、外部特徵、SHAP、區間、異常、UI 資料、測試
app_output/        區間校準檔、異常排名等應用所需結果
shap_output/       SHAP 圖與數值
eda_output/        EDA 圖表
report_assets/     報告用截圖
REPORT.md          完整報告
DATA_DICTIONARY.md 欄位說明
```

## 安裝
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 線上展示
**Live demo:<https://nyc-airbnb-price-model-zrdr2rkjxx347gbbwhc7jb.streamlit.app>**(Streamlit Community Cloud,免費方案)。閒置約 12 小時會休眠,第一次打開需等待重啟與載入模型,請耐心等候。

## 模型下載
**Release v1.0.0:<https://github.com/kyocoolcool/nyc-airbnb-price-model/releases/tag/v1.0.0>**,內含模型 B、C 與 `SHA256SUMS.txt`。放置路徑與檔名對照見下方「應用需要的檔案」。

## 執行應用
```
streamlit run app/streamlit_app.py
```
開啟 http://localhost:8501。靜態版 `app/index.html` 不需伺服器,但只顯示預先算好的樣本,沒有接模型。

### 應用需要的檔案
| 檔案 | 用途 | 是否在 repo |
|---|---|---|
| `models_no_avail/price_model.joblib`(模型 B,150 MB) | 「輸入房源」分頁 | 是,以 Git LFS 儲存 |
| `models_external/price_model.joblib`(模型 C,69 MB) | 「以房源 ID 查詢」分頁 | 是,以 Git LFS 儲存 |
| `app_output/` | 區間校準、異常排名 | 是 |
| `airbnb_clean.csv`、`split_ids.csv`、`external/features_2026.csv` | 「以房源 ID 查詢」分頁 | 是 |

模型檔以 [Git LFS](https://git-lfs.com) 儲存,clone 前請先安裝:
```
brew install git-lfs     # macOS;其他系統見官網
git lfs install
git clone <repo-url>
```
若沒有安裝 LFS,clone 到的 `.joblib` 只是幾行文字的指標檔,應用會載入失敗。補救方式擇一:
- 安裝 LFS 後在 repo 內執行 `git lfs pull`。
- 不想裝 LFS:從 [Release v1.0.0](https://github.com/kyocoolcool/nyc-airbnb-price-model/releases/tag/v1.0.0) 下載模型檔,放到對應路徑(`price_model_B_no_avail.joblib` → `models_no_avail/price_model.joblib`,`price_model_C_external.joblib` → `models_external/price_model.joblib`),並可用 `SHA256SUMS.txt` 驗證。
- 用腳本重新訓練(見下方「重現流程」)。

## 重現流程
腳本用法皆寫在各檔開頭的說明。順序概要:

```
python -I scripts/01_clean.py new_york_listings_2024.csv airbnb_clean.csv
python -I scripts/03_apply_split.py airbnb_clean.csv split_ids.csv data_split
python -I scripts/05_train.py data_split models_no_avail availability_365   # 模型 B
python -I scripts/08_build_external_features.py <Inside Airbnb listings.csv> external/features_2026.csv
python -I scripts/10_train_external.py data_split external/features_2026.csv models_external models_no_avail
python -I scripts/12_interval.py data_split external/features_2026.csv app_output
python -I scripts/13_anomaly.py airbnb_clean.csv external/features_2026.csv app_output
```
指令是依各腳本的用法說明整理,我未從頭完整跑過一遍;`05_train.py` 的特徵排除參數與 `10_train_external.py` 的前一版預測目錄請對照腳本與報告第 6 節。

## 資料來源
- **NYC Airbnb 2024 房源**:[Kaggle 資料集](https://www.kaggle.com/datasets/vrindakallu/new-york-dataset),原始檔 `new_york_listings_2024.csv` 不在 repo 內,請自行下載並確認授權。
- **外部特徵**:[Inside Airbnb](https://insideairbnb.com/get-the-data/) 2026-09-14 NYC 房源檔,以 `id` 配對,約 52% 配得上。原始檔未放入 repo。

## 授權與署名
- 原始資料集 [NYC Airbnb 2024(Kaggle,vrindakallu)](https://www.kaggle.com/datasets/vrindakallu/new-york-dataset)採用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。
- 本 repo 內由它衍生的資料(`airbnb_clean.csv`、`data_split/`、`split_ids.csv`,內容為清理、新增欄位與切分後的結果)同樣以 **CC BY-SA 4.0** 釋出,並標示為已修改。
- 外部特徵 `external/features_2026.csv` 由 [Inside Airbnb](https://insideairbnb.com/get-the-data/)(2026-09-14 NYC 房源檔)衍生,該資料採用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本檔為擷取、轉換後的特徵(例如描述長度、設施數量),已修改,不含原始文字內容。
- 程式碼(`app/`、`scripts/`)採用 [MIT License](LICENSE)。MIT 只涵蓋程式碼,上述資料檔各依其來源授權(CC BY-SA 4.0 或 CC BY 4.0)。

## 限制(詳見報告第 8 節)
- 價格是房東刊登價,不能直接當成交價或收益。
- 外部特徵來自 2026 年快照,價格來自 2024 年,時間不一致。
- 異常偵測沒有真實標籤,只做了注入測試,未驗證精確率。
- 高價房源仍被系統性低估。
- test 切分在實驗過程中被看過多次,數字可能略偏樂觀。
