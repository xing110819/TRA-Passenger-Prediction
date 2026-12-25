# 基於機器學習與 Gradio 的臺鐵車站人流預測系統

## 1. 專題介紹

本專題為人工智慧與雲端運算課程之期末專案。

透過政府開放資料取得臺鐵各車站歷史進出站人數，
結合日期、星期、假日及連續假期等特徵，
自行訓練機器學習模型，預測指定車站及日期的
每日進站人數與出站人數。

最終使用 Gradio 建立人工智慧網站，
提供使用者查詢及預測車站人流的功能。

## 2. 開發目的

- 分析臺鐵車站歷史旅運人數。
- 分析平日、假日及連續假期對人流的影響。
- 自行訓練機器學習預測模型。
- 比較不同模型的預測表現。
- 建立可互動的 Gradio 人工智慧網站。

本專題不使用大語言模型、RAG 或 Chat API 進行預測。

## 3. 開發環境

- Windows
- Visual Studio Code
- Python 3.12.10
- Pandas
- NumPy
- Scikit-learn
- CatBoost
- Gradio
- Plotly
- Joblib
- Git / GitHub

## 4. 資料來源

| 資料名稱 | 資料來源 |
|---|---|
| 臺鐵每日各站點進出站人數 | https://data.gov.tw/dataset/8792 |
| 臺鐵車站基本資料集 | https://data.gov.tw/dataset/33425 |
| 政府行政機關辦公日曆表 | https://data.gov.tw/dataset/123662 |

資料下載日期：2026/12/25

原始資料來自政府資料開放平臺，
由本專題自行進行資料清理、整合及特徵工程。

## 5. 資料處理結果

| 項目 | 數量 |
|---|---:|
| 2019 至 2025 年歷史資料 | 580,005 筆 |
| 2026 年資料 | 79,910 筆 |
| 合併後有效資料 | 659,915 筆 |
| 歷史資料涵蓋車站 | 244 站 |
| 符合完整度條件的車站 | 234 站 |
| 最終建模資料 | 419,635 筆 |
| 最終建模資料空值數量 | 0 |

## 6. 專題檔案說明

| 檔案名稱 | 用途 |
|---|---|
| data/rawdata/ | 政府提供的原始資料 |
| data/cleaned.csv | 清理及整合後的資料 |
| data/processed.csv | 特徵工程後的建模資料 |
| data/station_coverage.csv | 各車站資料完整度統計 |
| data/calendar_features.csv | 日期及假日特徵資料 |
| preprocess.py | 資料清理與整合程式 |
| features.py | 特徵工程及車站篩選程式 |
| requirements.txt | Python 套件清單 |
| DEVELOPMENT_LOG.md | 專題開發紀錄 |

## 7. 安裝與執行方式

建立 Python 虛擬環境：

```powershell
python -m venv .venv
```

安裝所需套件：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

執行資料清理：

```powershell
.\.venv\Scripts\python.exe preprocess.py
```

執行特徵工程：

```powershell
.\.venv\Scripts\python.exe features.py
```

## 8. 預計使用的模型

- CatBoost Regressor
- Random Forest Regressor

模型訓練與測試尚未完成。

## 9. 預測限制

本專題預測的是每日車站進出站人數，
並非即時車站人數或列車車廂擁擠程度。

## 10. 開發進度

- [x] 問題定義
- [x] 開發環境建置
- [x] 原始資料收集
- [x] 資料清理
- [x] 車站資料完整度分析
- [x] 特徵工程
- [ ] GitHub 版本上傳
- [ ] 模型訓練
- [ ] 模型測試與評估
- [ ] Gradio 網站建置
- [ ] 專題 PDF 報告
- [ ] 成果展示影片

## 11. 參考資料

- 政府資料開放平臺：https://data.gov.tw/
- Gradio 官方文件：https://www.gradio.app/docs/
- Scikit-learn 官方文件：https://scikit-learn.org/
- CatBoost 官方文件：https://catboost.ai/docs/

## 12. 開發紀錄

詳細開發過程請參閱 DEVELOPMENT_LOG.md。