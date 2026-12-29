# 基於機器學習與 Gradio 的臺鐵車站人流預測系統

開發進度：V2.1（2026/12/29），模型訓練與優化完成，四種方法的統一評估尚未完成。

## 1. 專題介紹

本專題為人工智慧與雲端運算課程之期末專案。

透過政府開放資料取得臺鐵各車站歷史進出站人數，
結合日期、星期、假日及連續假期等特徵，
自行訓練機器學習模型，預測指定車站及日期的
每日進站人數與出站人數。

最終將使用 Gradio 建立人工智慧網站，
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
- Scikit-learn 1.10.0
- CatBoost
- Gradio
- Plotly
- Joblib
- Matplotlib
- Git / GitHub

套件版本以 `requirements.txt` 為準。
Random Forest 模型已使用 Scikit-learn 1.10.0 重新訓練，
與目前套件清單一致；若使用不同版本，建議在相同資料與設定下重新訓練，
不要直接忽略模型載入的版本不相容警告。

## 4. 資料來源

| 資料名稱 | 資料來源 |
|---|---|
| 臺鐵每日各站點進出站人數 | https://data.gov.tw/dataset/8792 |
| 臺鐵車站基本資料集 | https://data.gov.tw/dataset/33425 |
| 政府行政機關辦公日曆表 | https://data.gov.tw/dataset/123662 |

資料下載日期：2026/12/25

原始資料來自政府資料開放平臺，
由本專題自行進行資料清理、整合及特徵工程。

旅運資料涵蓋 2019/04/23 至 2026/12/01，
辦公日曆表涵蓋 2018 至 2027 年。

## 5. 資料處理結果

| 項目 | 數量 |
|---|---:|
| 2019 至 2025 年歷史資料 | 580,005 筆 |
| 2026 年資料 | 79,910 筆 |
| 合併後有效資料 | 659,915 筆 |
| 歷史資料涵蓋車站 | 244 站 |
| 2022 年以後資料 | 426,315 筆 |
| 第一階段符合完整度條件的車站 | 234 站 |
| 第一階段特徵工程資料（processed.csv） | 419,635 筆 |
| 第一階段建模資料空值數量 | 0 |

### 5.1 資料集切分（第二階段）

為模擬使用歷史資料預測未來人流，本專題依日期進行切分，而非隨機抽樣。
車站篩選只使用訓練期間（2022–2024 年）的資料完整度；
完整度達 95% 的 234 站作為三個資料集共同的建模範圍。

| 資料集 | 日期範圍 | 筆數 | 比例 | 用途 |
|---|---|---:|---:|---|
| 訓練集 | 2022/01/01–2024/12/31 | 256,146 | 61.05% | 訓練模型 |
| 驗證集 | 2025/01/01–2025/12/31 | 85,145 | 20.29% | 評估及選擇模型 |
| 測試集 | 2026/01/01–2026/12/01 | 78,304 | 18.66% | 最終獨立評估 |
| 合計 | | 419,595 | 100% | |

- 三個資料集各涵蓋 234 站，皆為 14 欄、無空值，日期互不重疊。
- 第一階段的 419,635 筆為特徵工程成果；第二階段改用訓練期間完整度篩選，最終切分得到 419,595 筆。模型訓練以 `data/splits/` 為準。
- 測試集目前尚未用於模型訓練、調參或選擇模型。

## 6. 專題檔案說明

| 檔案名稱 | 用途 |
|---|---|
| data/rawdata/ | 政府提供的原始資料 |
| data/cleaned.csv | 清理及整合後的資料 |
| data/processed.csv | 第一階段特徵工程後的資料 |
| data/station_coverage.csv | 各車站資料完整度統計 |
| data/calendar_features.csv | 日期及假日特徵資料 |
| data/splits/train.csv | 訓練集 |
| data/splits/validation.csv | 驗證集 |
| data/splits/test.csv | 獨立測試集 |
| data/splits/train_station_coverage.csv | 訓練期間車站完整度統計 |
| preprocess.py | 資料清理與整合程式 |
| features.py | 特徵工程及車站篩選程式 |
| split_data.py | 依日期切分資料集 |
| train_catboost.py | 訓練原始 CatBoost 進站及出站模型 |
| train_random_forest.py | 訓練 Random Forest 進站及出站模型 |
| train_catboost_residual.py | 訓練 CatBoost 殘差修正模型 |
| evaluate.py | 目前的三種方法初步驗證比較；四種方法最終比較待更新 |
| models/ | 六個已訓練模型及殘差設定檔 |
| results/ | 各模型驗證指標、特徵重要性、權重比較與比較圖表 |
| requirements.txt | Python 套件清單 |
| DEVELOPMENT_LOG.md | 專題開發紀錄 |

## 7. 安裝與執行方式

以 VS Code 開啟專題根目錄，使用 PowerShell 執行。
如尚未取得專案，可使用：

```powershell
git clone https://github.com/xing110819/TRA-Passenger-Prediction.git
cd TRA-Passenger-Prediction
```

建立 Python 虛擬環境：

```powershell
python -m venv .venv
```

安裝所需套件：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

若要從原始資料重現完整流程，先依開發紀錄準備原始資料，再依序執行：

```powershell
.\.venv\Scripts\python.exe preprocess.py
.\.venv\Scripts\python.exe features.py
.\.venv\Scripts\python.exe split_data.py
.\.venv\Scripts\python.exe train_catboost.py
.\.venv\Scripts\python.exe train_random_forest.py
.\.venv\Scripts\python.exe train_catboost_residual.py
```

原始三種預測方法的初步驗證集比較：

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

目前訓練成果及切分資料均已保存；若直接使用相容版本的已訓練模型，不必重新訓練。
重新執行上述訓練程式會更新對應的模型及結果檔。

**注意：目前的 evaluate.py 尚未納入 CatBoost 殘差模型。**
後續須先完善四種方法的驗證比較及選模流程，再以獨立測試集評估；
此版本不建議直接執行 `evaluate.py --test`。

## 8. 模型與驗證集初步成果

### 8.1 使用方法

- 歷史平均法：基準方法，以訓練資料的車站與星期歷史平均人流作為預測值。
- CatBoost Regressor：原始模型，直接預測進站及出站人數。
- Random Forest Regressor：使用 100 棵決策樹，車站代碼經 One-Hot Encoding。
- CatBoost 殘差模型：在歷史平均預測值上加上模型學習的殘差修正值。

原始機器學習模型使用車站代碼以及九項日曆特徵，分別預測進站和出站。
殘差模型額外使用歷史平均及最近一年平均兩項特徵。
為避免資料洩漏，以 2022 年建立 2023 年特徵、以 2022–2023 年建立 2024 年特徵，
並以 2022–2024 年資料建立 2025 年驗證集特徵。

### 8.2 2025 年驗證集比較

下表整合已產生的原始比較結果及殘差模型驗證結果，
不是 2026 年獨立測試集成果。

| 方法 | 進站 MAE（人） | 進站 RMSE（人） | 進站 R² | 出站 MAE（人） | 出站 RMSE（人） | 出站 R² |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost | 1232.52 | 4169.56 | 0.5822 | 1186.02 | 3986.89 | 0.6173 |
| Random Forest | 1492.61 | 2332.94 | 0.8692 | 1481.68 | 2323.93 | 0.8700 |
| 歷史平均法 | 474.57 | 1210.77 | 0.9648 | 473.81 | 1224.17 | 0.9639 |
| CatBoost 殘差模型 | 419.54 | **875.37** | 0.9816 | 418.84 | **892.18** | 0.9808 |

MAE 為平均絕對誤差，RMSE 為均方根誤差，兩者越低越好；R² 為決定係數，並非預測準確率。

以驗證集 RMSE 為選擇標準，CatBoost 殘差模型為目前表現最佳的候選方法。
相較歷史平均法，進站 RMSE 降低 27.70%，出站 RMSE 降低 27.12%。
進、出站殘差模型的最佳修正權重皆為 1.0，均保留 17 棵樹。

後續須更新統一評估程式並確認驗證集選擇，才能使用獨立測試集評估，
不可再依測試集結果調整模型或選擇權重。

## 9. 預測限制

- 本專題預測的是每日車站進出站人數，並非即時車站人數或列車車廂擁擠程度。
- 目前篩選 234 個資料完整度符合條件的車站，不涵蓋所有車站。
- 預測依據為歷史旅運與日期、假日特徵，未直接納入臨時活動、天候、突發事故及班次異動等因素。
- 目前指標來自驗證集，未完成獨立測試集評估；Gradio 網站尚未建置。

## 10. 開發進度

- [x] 問題定義
- [x] 開發環境建置
- [x] 原始資料收集
- [x] 資料清理
- [x] 車站資料完整度分析
- [x] 特徵工程
- [x] GitHub V1.0 及 V2.0 版本上傳
- [x] 訓練集、驗證集、測試集切分
- [x] CatBoost 模型訓練
- [x] Random Forest 模型訓練與相容性重訓
- [x] 歷史平均法及初步驗證集比較
- [x] CatBoost 殘差模型優化
- [x] 六個已訓練模型載入確認
- [x] V2.1 開發文件更新
- [ ] 四種預測方法的統一驗證與最終選模
- [ ] 2026 年獨立測試集評估
- [ ] Gradio 網站建置
- [ ] 網站功能測試
- [ ] 專題 PDF 報告
- [ ] 成果展示及程式碼說明影片

## 11. 參考資料

- 政府資料開放平臺：https://data.gov.tw/
- Gradio 官方文件：https://www.gradio.app/docs/
- Scikit-learn 官方文件：https://scikit-learn.org/
- CatBoost 官方文件：https://catboost.ai/docs/

## 12. 開發紀錄

詳細開發過程請參閱 [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md)。

- V1.0（2026/12/25）：資料收集、資料清理、特徵工程。
- V2.0（2026/12/29）：資料集切分、模型訓練、驗證比較及殘差模型優化。
- V2.1（2026/12/29）：使用主要開發環境重新訓練 Random Forest、確認模型可載入、更新開發文件。