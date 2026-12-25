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