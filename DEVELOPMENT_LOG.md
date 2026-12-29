# 臺鐵車站人流預測系統－開發紀錄

## 2026/12/25

### 1. 開發環境建置

- 使用 Visual Studio Code
- 安裝 Python 3.12.10
- 建立 .venv 虛擬環境
- 安裝 Pandas、NumPy、Scikit-learn、
  CatBoost、Gradio、Plotly、Joblib

#### 建立虛擬環境

```powershell
python -m venv .venv
```

#### 安裝 Python 套件

```powershell
.\.venv\Scripts\python.exe -m pip install pandas numpy scikit-learn catboost gradio plotly joblib
```

#### 遇到的問題與解決方式

PowerShell 無法執行 Activate.ps1，
因此直接使用虛擬環境內的 python.exe 執行程式，
不需要變更 PowerShell 執行原則。

### 2. 原始資料收集

從政府資料開放平臺自行下載公開資料，
作為本專題的機器學習建模資料來源。

#### 資料來源

- 臺鐵每日各站點進出站人數
  https://data.gov.tw/dataset/8792

- 臺鐵車站基本資料集
  https://data.gov.tw/dataset/33425

- 政府行政機關辦公日曆表
  https://data.gov.tw/dataset/123662

資料下載日期：2026/12/25

| 資料項目 | 資料範圍 |
|---|---|
| 歷史旅運資料 | 2019/04/23 至 2025/12/31 |
| 2026 年旅運資料 | 2026/01/01 至 2026/12/01 |
| 政府行政機關辦公日曆表 | 2018 至 2027 年 |

#### 資料下載方式

1. 進入政府資料開放平臺。
2. 搜尋「臺鐵每日各站點進出站人數」。
3. 下載第一個 JSON 檔案（2026 年旅運紀錄）。
4. 下載第二個壓縮檔（2019/04/23 至 2025/12/31）。
5. 進入臺鐵車站基本資料集，下載 JSON 檔案。
6. 下載政府行政機關辦公日曆表 CSV 檔案。
7. 統一重新命名檔案。
8. 將所有原始資料放入 data/rawdata/ 資料夾。

#### 原始資料檔案命名

| 資料內容 | 重新命名後的檔案 |
|---|---|
| 車站基本資料 | stations.json |
| 2019 至 2025 年旅運資料 | historical_20190423_20251231.zip |
| 2026 年旅運資料 | ridership_2026.json |
| 政府行政機關辦公日曆表 | calendar.csv |

#### 旅運資料主要欄位

| 原始欄位名稱 | 欄位用途 |
|---|---|
| trnOpDate | 乘車日期 |
| staCode | 車站代碼 |
| gateInComingCnt | 進站人數 |
| gateOutGoingCnt | 出站人數 |

不同年度的原始資料欄位命名可能不同，
因此需要統一欄位名稱及格式。

#### 車站基本資料使用欄位

| 欄位名稱 | 欄位用途 |
|---|---|
| stationCode | 車站代碼 |
| stationName | 車站中文名稱 |

利用車站代碼作為關聯欄位，
將旅運資料與車站基本資料進行整合。

#### 政府行政機關辦公日曆表欄位

| 欄位名稱 | 欄位用途 |
|---|---|
| date | 日期 |
| year | 年份 |
| name | 節日名稱 |
| isholiday | 是否放假 |
| holidaycategory | 假日類別 |
| description | 說明 |

加入辦公日曆資料的目的，
是讓模型能夠學習不同日期、假日及連續假期
與車站旅運人數之間的關係。

#### 各階段資料用途

| 資料 | 用途 |
|---|---|
| rawdata/ | 保存政府提供的原始資料 |
| cleaned.csv | 保存清理及整合後的資料 |
| processed.csv | 保存特徵工程後的建模資料 |
| station_coverage.csv | 保存各車站資料完整度統計 |
| calendar_features.csv | 保存日期及假日特徵 |

保留不同階段的資料，
方便日後重新訓練模型、檢查資料處理結果，
以及確認原始資料來源。

### 3. 資料清理（preprocess.py）

#### 處理目的

將不同年度、不同格式的旅運資料
整合成統一的 CSV 資料集。

#### 處理步驟

1. 使用 ZipFile 讀取歷史資料壓縮檔。
2. 讀取歷史 CSV 及 2026 年 JSON 資料。
3. 統一不同年度的欄位名稱。
4. 合併歷史資料與近期資料。
5. 統一日期格式。
6. 統一車站代碼為四位數格式。
7. 將進站及出站人數轉換為數值。
8. 檢查空值、負數及無效資料。
9. 檢查並移除完全相同的重複資料。
10. 利用車站代碼對應車站中文名稱。
11. 依照日期及車站代碼排序。
12. 輸出 cleaned.csv。

#### 統一後的資料欄位

| 欄位名稱 | 欄位用途 |
|---|---|
| date | 日期 |
| station_code | 車站代碼 |
| entry_count | 進站人數 |
| exit_count | 出站人數 |
| station_name | 車站中文名稱 |

#### 執行方式

```powershell
.\.venv\Scripts\python.exe preprocess.py
```

#### 處理結果

| 項目 | 結果 |
|---|---:|
| 歷史資料筆數 | 580,005 |
| 2026 年資料筆數 | 79,910 |
| 合併資料筆數 | 659,915 |
| 無效資料筆數 | 0 |
| 最終有效資料筆數 | 659,915 |
| 歷史資料涵蓋車站數量 | 244 |

輸出檔案：data/cleaned.csv

### 4. 特徵工程（features.py）

#### 處理目的

將原始日期及政府行政機關辦公日曆資料，
轉換為機器學習模型可以使用的輸入特徵。

#### 處理步驟

1. 讀取 cleaned.csv。
2. 選取 2022 年以後的旅運資料。
3. 讀取政府行政機關辦公日曆表。
4. 建立完整的日期序列。
5. 整合日期與假日資訊。
6. 建立日期相關特徵。
7. 建立放假日、補班日及連假相關特徵。
8. 統計各車站的歷史資料完整度。
9. 篩選資料完整度達 95% 的車站。
10. 檢查資料是否存在空值。
11. 輸出特徵工程及完整度統計檔案。

#### 新增特徵欄位

| 欄位名稱 | 用途 |
|---|---|
| month | 月份 |
| day | 日期中的日 |
| weekday | 星期幾 |
| is_weekend | 是否為週末 |
| is_day_off | 是否為放假日 |
| is_makeup_workday | 是否為補班日 |
| holiday_length | 連續放假天數 |
| is_before_holiday | 是否為放假前一個工作日 |
| is_after_holiday | 是否為放假後第一個工作日 |

#### 車站資料完整度篩選

為避免部分車站因歷史紀錄不足，
影響模型訓練與預測結果，
本專題選擇資料完整度達 95% 的車站作為建模對象。

95% 為本專題自行設定的資料篩選門檻。

資料完整度計算方式：

資料完整度 = 實際有效紀錄天數 / 統計期間總天數 × 100%

資料缺少也可能與車站啟用時間或營運狀態有關，
不一定代表原始資料存在錯誤。

#### 執行方式

```powershell
.\.venv\Scripts\python.exe features.py
```

#### 處理結果

| 項目 | 結果 |
|---|---:|
| 原始有效資料筆數 | 659,915 |
| 2022 年以後資料筆數 | 426,315 |
| 符合條件的車站 | 234 |
| 最終建模資料筆數 | 419,635 |
| 資料空值總數 | 0 |
| 資料欄位數量 | 14 |

#### 輸出檔案

- data/processed.csv
- data/station_coverage.csv
- data/calendar_features.csv

目前已完成資料清理及特徵工程，
尚未開始模型訓練。

### 5. GitHub 版本管理

#### 建立目的

使用 GitHub 保存專題程式碼、原始資料、
處理後的資料及各階段開發紀錄。

透過 Git 版本管理保存每次開發進度，
方便日後檢查程式修改內容及重新執行專題。

#### 目前已準備的檔案

- preprocess.py：資料清理程式
- features.py：特徵工程程式
- README.md：專題介紹及使用說明
- DEVELOPMENT_LOG.md：專題開發紀錄
- .gitignore：不需要上傳的檔案清單
- data/：原始資料及處理後的資料

#### .gitignore 設定

```gitignore
.venv/
__pycache__/
*.pyc
.env
catboost_info/
```

排除 Python 虛擬環境、快取檔案、
環境設定及 CatBoost 自動產生的暫存紀錄。

#### 套件清單

預計使用以下指令建立 requirements.txt：

```powershell
.\.venv\Scripts\python.exe -m pip freeze | Set-Content -Encoding UTF8 requirements.txt
```

方便其他使用者重新建立相同的 Python 執行環境。

#### GitHub 專題名稱

TRA-Passenger-Prediction

#### 目前進度

準備將模型訓練前的專題檔案保存至 GitHub。

### 6. 後續開發規劃

- [ ] 完成第一次 GitHub 上傳
- [ ] 劃分訓練集、驗證集及測試集
- [ ] 訓練 CatBoost 模型
- [ ] 訓練 Random Forest 模型
- [ ] 比較模型預測表現
- [ ] 使用獨立測試資料評估模型
- [ ] 建立 Gradio 人工智慧網站
- [ ] 網站功能測試
- [ ] 整理專題 PDF 報告
- [ ] 錄製成果展示及程式碼說明影片

---

## 2026/12/29

本日完成第二階段：資料集切分、原始模型訓練、初步驗證集比較、CatBoost 殘差模型優化，以及已訓練模型的載入確認。12/25 的內容保留為當日歷史紀錄；本日狀態以本節為準。

### 7. 資料集切分（split_data.py）

#### 處理目的

使用時間順序區分訓練、驗證及測試資料，
模擬使用歷史旅運紀錄預測未來人流，避免隨機切分造成未來資料提前進入訓練。
只依訓練期間的車站完整度決定建模車站，避免使用驗證集或測試集來篩選車站。

#### 處理步驟

1. 讀取 data/cleaned.csv 與 data/calendar_features.csv。
2. 保留 2022 年起的旅運資料，整合日期特徵。
3. 設定 2022–2024 年為訓練期間，共 1,096 天。
4. 計算訓練期間各車站的有效紀錄天數及資料完整度。
5. 保留完整度達 95% 的車站。
6. 依相同車站名單分別建立訓練集、驗證集及測試集。
7. 確認空值、欄位及日期重疊情形。

#### 執行方式

```powershell
.\.venv\Scripts\python.exe split_data.py
```

#### 處理結果

| 項目 | 結果 |
|---|---:|
| 原始有效資料 | 659,915 筆 |
| 2022 年以後資料 | 426,315 筆 |
| 訓練期間總天數 | 1,096 天 |
| 訓練期間車站數量 | 242 站 |
| 車站完整度門檻 | 95% |
| 符合條件的車站 | 234 站 |
| 最終切分資料 | 419,595 筆 |
| 空值總數 | 0 |
| 日期重疊檢查 | 通過 |

| 資料集 | 開始日期 | 結束日期 | 筆數 | 比例 |
|---|---|---|---:|---:|
| 訓練集 | 2022/01/01 | 2024/12/31 | 256,146 | 61.05% |
| 驗證集 | 2025/01/01 | 2025/12/31 | 85,145 | 20.29% |
| 測試集 | 2026/01/01 | 2026/12/01 | 78,304 | 18.66% |
| 合計 | | | 419,595 | 100% |

各資料集均涵蓋 234 站及 14 個欄位。

第一階段的 processed.csv 有 419,635 筆；本階段改以訓練期間的完整度篩選，最終切分得到 419,595 筆，後續以 data/splits/ 內的資料為準。

#### 輸出檔案

- data/splits/train.csv
- data/splits/validation.csv
- data/splits/test.csv
- data/splits/train_station_coverage.csv

### 8. CatBoost 模型訓練（train_catboost.py）

#### 訓練目的與設定

分別訓練進站人數（entry_count）及出站人數（exit_count）的迴歸模型。
使用訓練集 256,146 筆、驗證集 85,145 筆，
輸入特徵為車站代碼及九項日期、假日特徵，共 10 項。

- 最大迭代次數：500
- 樹深度：8
- 學習率：0.05
- 以驗證集 RMSE 搭配 Early Stopping 選擇最佳模型。
- 未使用獨立測試集。

#### 執行方式

```powershell
.\.venv\Scripts\python.exe train_catboost.py
```

#### 2025 年驗證集結果

| 預測目標 | MAE（人） | RMSE（人） | R² | 保留樹數 |
|---|---:|---:|---:|---:|
| 進站人數 | 1232.5185 | 4169.5555 | 0.5822 | 497 |
| 出站人數 | 1186.0183 | 3986.8905 | 0.6173 | 499 |

#### 輸出檔案

- models/catboost_entry.cbm
- models/catboost_exit.cbm
- results/catboost_entry_importance.csv
- results/catboost_exit_importance.csv
- results/catboost_validation_metrics.csv

### 9. Random Forest 模型訓練（train_random_forest.py）

#### 訓練目的與設定

以相同的訓練集、驗證集及原始 10 項特徵進行訓練，以便比較不同演算法的表現。
車站代碼採 One-Hot Encoding，資料轉換與迴歸模型以 Pipeline 保存。

- 決策樹數量：100
- 最大深度：18
- 最小葉節點樣本數：3
- 分別建立進、出站模型。

#### 執行方式

```powershell
.\.venv\Scripts\python.exe train_random_forest.py
```

#### 2025 年驗證集結果

| 預測目標 | MAE（人） | RMSE（人） | R² | 決策樹數量 |
|---|---:|---:|---:|---:|
| 進站人數 | 1492.610865 | 2332.944647 | 0.869189 | 100 |
| 出站人數 | 1481.684652 | 2323.927051 | 0.869980 | 100 |

#### 輸出檔案

- models/random_forest_entry.joblib
- models/random_forest_exit.joblib
- results/random_forest_entry_importance.csv
- results/random_forest_exit_importance.csv
- results/random_forest_validation_metrics.csv

### 10. 初步模型比較（evaluate.py）

以訓練期間按車站與星期計算的歷史平均人流作為基準，
初步比較歷史平均法、CatBoost、Random Forest 三種方法在 2025 年驗證集的表現。

#### 執行方式

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

#### 評估指標

- MAE：平均絕對誤差，越低越好。
- RMSE：均方根誤差，對較大的預測誤差更敏感，越低越好。
- R²：決定係數，通常越高越好，不等同於預測準確率。

| 預測目標 | 方法 | MAE（人） | RMSE（人） | R² |
|---|---|---:|---:|---:|
| 進站 | CatBoost | 1232.52 | 4169.56 | 0.5822 |
| 進站 | Random Forest | 1492.61 | 2332.94 | 0.8692 |
| 進站 | 歷史平均法 | 474.57 | 1210.77 | 0.9648 |
| 出站 | CatBoost | 1186.02 | 3986.89 | 0.6173 |
| 出站 | Random Forest | 1481.68 | 2323.93 | 0.8700 |
| 出站 | 歷史平均法 | 473.81 | 1224.17 | 0.9639 |

兩個原始機器學習模型中，Random Forest 的 RMSE 較低。
但是歷史平均法的 MAE、RMSE 皆低於兩者，顯示原始模型仍有改善空間，
因此後續改採歷史平均法結合 CatBoost 的殘差修正方式。

#### 輸出檔案

- results/validation_comparison.csv
- results/validation_model_comparison.png
- results/model_selection.csv

原本的 model_selection.csv 僅為兩個原始機器學習模型的選擇結果，並非四種方法的最終選模紀錄。

### 11. CatBoost 殘差模型優化（train_catboost_residual.py）

#### 優化目的

保留歷史平均法作為基礎預測，
讓 CatBoost 學習實際人數與歷史平均預測之間的差值（殘差），
再對歷史平均預測結果進行修正。新增程式及模型，保留原始 CatBoost 和 Random Forest 模型以供比較。

#### 避免資料洩漏

| 資料年份 | 用途 | 建立歷史特徵時所使用的資料 | 筆數 |
|---|---|---|---:|
| 2022 | 歷史參考 | — | — |
| 2023 | 殘差訓練 | 2022 年 | 85,375 |
| 2024 | 殘差訓練 | 2022–2023 年 | 85,477 |
| 2025 | 驗證 | 2022–2024 年 | 85,145 |

殘差訓練共 170,852 筆，使用原始 10 項特徵及歷史平均、最近一年平均，共 12 項。
2025 年驗證集的歷史特徵僅由訓練資料建立。

預測人數 = 歷史平均人數 + 修正權重 × CatBoost 預測殘差

預測值若為負數，截為 0。
在驗證集比較 0、0.25、0.5、0.75、1.0 五種修正權重，
以 RMSE 最小為選擇標準。

#### 執行方式

```powershell
.\.venv\Scripts\python.exe train_catboost_residual.py
```

#### 優化結果

| 預測目標 | MAE（人） | RMSE（人） | R² | 最佳權重 | 保留樹數 |
|---|---:|---:|---:|---:|---:|
| 進站人數 | 419.539052 | 875.366787 | 0.981583 | 1.0 | 17 |
| 出站人數 | 418.839186 | 892.176649 | 0.980837 | 1.0 | 17 |

| 預測目標 | 歷史平均法 RMSE（人） | 殘差模型 RMSE（人） | RMSE 改善比例 |
|---|---:|---:|---:|
| 進站 | 1210.765086 | 875.366787 | 27.70% |
| 出站 | 1224.173445 | 892.176649 | 27.12% |

根據驗證集 RMSE，CatBoost 殘差模型目前是進、出站兩項預測的最佳候選方法。
由於尚未執行獨立測試集評估，不能將上述指標視為最終泛化表現。

#### 輸出檔案

- models/catboost_residual_entry.cbm
- models/catboost_residual_exit.cbm
- models/catboost_residual_config.json
- results/catboost_residual_entry_importance.csv
- results/catboost_residual_exit_importance.csv
- results/catboost_residual_validation_metrics.csv
- results/catboost_residual_weight_comparison.csv

### 12. GitHub V2.0 版本管理

- V1.0（2026/12/25）：完成資料收集、資料清理及特徵工程。
- V2.0（2026/12/29）：完成資料集切分、模型訓練、驗證比較及殘差模型優化。
- V2.0 提交識別碼：ae396cb。
- V2.0 已推送至 main 分支，包含 29 個新增檔案；GitHub 與學校電腦當時確認同步。

專題網址：https://github.com/xing110819/TRA-Passenger-Prediction

### 13. 模型相容性與重訓確認（晚間補記）

主要開發環境為 Python 3.12.10、Scikit-learn 1.10.0。
學校所訓練的 Random Forest 模型原使用 Scikit-learn 1.9.1，無法直接在主要環境載入。

保留原本的程式碼、資料切分、模型參數及其他四個 CatBoost 模型，
只重新執行原有的 Random Forest 訓練程式。

```powershell
.\.venv\Scripts\python.exe train_random_forest.py
```

重新訓練後的六項驗證指標與原本結果在顯示至小數點後六位時相同。

| 項目 | 學校電腦 | 主要開發電腦 |
|---|---:|---:|
| 進站 MAE | 1492.610865 | 1492.610865 |
| 進站 RMSE | 2332.944647 | 2332.944647 |
| 進站 R² | 0.869189 | 0.869189 |
| 出站 MAE | 1481.684652 | 1481.684652 |
| 出站 RMSE | 2323.927051 | 2323.927051 |
| 出站 R² | 0.869980 | 0.869980 |
| 進站訓練時間（秒） | 76.13 | 49.65 |
| 出站訓練時間（秒） | 79.85 | 42.18 |
| 進站模型大小（MB） | 6.80 | 7.12 |
| 出站模型大小（MB） | 6.75 | 7.06 |

兩個新 Random Forest 模型皆已成功載入，四個 CatBoost 模型亦已通過載入確認。
本次重新產生兩個 Random Forest 模型及三個對應結果 CSV，
未重新切分資料、未改寫訓練程式，也未執行獨立測試集。

requirements.txt 原已固定 scikit-learn==1.10.0，故不需調整套件清單。
本次僅保留必要的重現性紀錄，不重複記載套件安裝及版本檢查過程。

### 14. 今日開發進度及 V2.1 提交準備

- [x] 原始資料收集、清理、車站完整度分析及特徵工程
- [x] 依時間切分訓練集、驗證集及測試集
- [x] 訓練 CatBoost、Random Forest 進出站模型
- [x] 歷史平均法及初步驗證集比較
- [x] CatBoost 殘差模型優化與權重選擇
- [x] GitHub V2.0 上傳
- [x] Random Forest 相容性重訓與六個模型載入確認
- [x] 更新 README.md 與 DEVELOPMENT_LOG.md
- [ ] GitHub V2.1 提交及遠端同步確認
- [ ] 更新 evaluate.py，完成四種方法的統一驗證比較與最終選模
- [ ] 以固定模型及權重進行 2026 年獨立測試集評估
- [ ] 建立 Gradio 人工智慧網站
- [ ] 網站功能測試
- [ ] 整理正式專題 PDF 報告
- [ ] 錄製成果展示影片（含程式碼說明），上傳 YouTube 並在報告中附上老師可存取的影片連結

#### 下一次開發順序

先修改 evaluate.py，將 CatBoost 殘差模型納入統一的四種方法驗證比較，
確認選擇標準與模型設定後，才執行獨立測試集評估。
接著建立 Gradio 網站、測試操作流程、更新文件及準備期末繳交資料。

目前測試集仍未用於模型評估，且網站尚未建置；
此階段不把驗證集結果寫成測試集表現，也不依獨立測試集結果重新調參或選模。