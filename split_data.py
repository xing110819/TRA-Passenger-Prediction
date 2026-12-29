from pathlib import Path
import pandas as pd

# ==============================
# 1. 設定資料路徑
# ==============================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = DATA_DIR / "splits"

# 設定資料切分日期
TRAIN_START = pd.Timestamp("2022-01-01")
VAL_START = pd.Timestamp("2025-01-01")
TEST_START = pd.Timestamp("2026-01-01")
TEST_END = pd.Timestamp("2027-01-01")

# 車站資料完整度門檻
MIN_COVERAGE = 0.95

# 日曆特徵欄位
CALENDAR_FEATURES = [
    "is_day_off",
    "month",
    "day",
    "weekday",
    "is_weekend",
    "is_makeup_workday",
    "holiday_length",
    "is_before_holiday",
    "is_after_holiday"
]

# ==============================
# 2. 讀取資料
# ==============================

print("開始讀取資料...")

ridership = pd.read_csv(
    DATA_DIR / "cleaned.csv",
    dtype={"station_code": str},
    encoding="utf-8-sig"
)

calendar = pd.read_csv(
    DATA_DIR / "calendar_features.csv",
    encoding="utf-8-sig"
)

print(f"原始有效資料：{len(ridership):,} 筆")

# ==============================
# 3. 統一日期及車站代碼格式
# ==============================

ridership["date"] = pd.to_datetime(ridership["date"])
calendar["date"] = pd.to_datetime(calendar["date"])

ridership["station_code"] = (
    ridership["station_code"]
    .str.strip()
    .str.zfill(4)
)

# 選取 2022 年至 2026 年的資料
ridership = ridership[
    (ridership["date"] >= TRAIN_START)
    & (ridership["date"] < TEST_END)
].copy()

print(f"2022 年以後資料：{len(ridership):,} 筆")

# 檢查資料是否有空值
if ridership.isna().any().any():
    raise ValueError("旅運資料存在空值，請先檢查資料。")

# 檢查同一車站、同一日期是否重複
if ridership.duplicated(["date", "station_code"]).any():
    raise ValueError("旅運資料存在重複紀錄。")

# 檢查日曆日期是否重複
if calendar["date"].duplicated().any():
    raise ValueError("日曆資料存在重複日期。")

# ==============================
# 4. 計算訓練期間車站完整度
# ==============================

train_raw = ridership[
    ridership["date"] < VAL_START
].copy()

# 2022 至 2024 年的總天數
expected_days = (VAL_START - TRAIN_START).days

coverage = (
    train_raw.groupby("station_code")["date"]
    .nunique()
    .reset_index(name="observed_days")
)

coverage["expected_days"] = expected_days

coverage["coverage_rate"] = (
    coverage["observed_days"] / expected_days
)

coverage["eligible"] = (
    coverage["coverage_rate"] >= MIN_COVERAGE
)

# 取得符合完整度條件的車站
eligible_stations = coverage.loc[
    coverage["eligible"],
    "station_code"
].tolist()

if not eligible_stations:
    raise ValueError("沒有符合完整度條件的車站。")

print("\n===== 車站完整度篩選 =====")
print(f"訓練期間總天數：{expected_days}")
print(f"完整度門檻：{MIN_COVERAGE:.0%}")
print(f"訓練期間車站數量：{len(coverage)}")
print(f"符合條件車站數量：{len(eligible_stations)}")

# 三組資料使用相同的建模車站
ridership = ridership[
    ridership["station_code"].isin(eligible_stations)
].copy()

# ==============================
# 5. 合併日曆特徵
# ==============================

dataset = ridership.merge(
    calendar[["date"] + CALENDAR_FEATURES],
    on="date",
    how="left",
    validate="many_to_one"
)

# 檢查合併後是否有空值
missing_count = dataset.isna().sum().sum()

if missing_count > 0:
    raise ValueError(f"合併後存在 {missing_count} 個空值。")

dataset = dataset.sort_values(
    ["date", "station_code"]
).reset_index(drop=True)

# ==============================
# 6. 按照時間切分資料集
# ==============================

train = dataset[
    dataset["date"] < VAL_START
].copy()

validation = dataset[
    (dataset["date"] >= VAL_START)
    & (dataset["date"] < TEST_START)
].copy()

test = dataset[
    (dataset["date"] >= TEST_START)
    & (dataset["date"] < TEST_END)
].copy()

# 確認三組資料皆存在
if train.empty or validation.empty or test.empty:
    raise ValueError("資料集切分後有空的資料集。")

# 確認不同資料集沒有日期重疊
assert train["date"].max() < validation["date"].min()
assert validation["date"].max() < test["date"].min()

# 確認切分前後資料總筆數一致
assert len(train) + len(validation) + len(test) == len(dataset)

# ==============================
# 7. 輸出資料集
# ==============================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

train.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False,
    encoding="utf-8-sig"
)

validation.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False,
    encoding="utf-8-sig"
)

test.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False,
    encoding="utf-8-sig"
)

coverage.to_csv(
    OUTPUT_DIR / "train_station_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==============================
# 8. 顯示資料集統計結果
# ==============================

def show_summary(name, df):
    ratio = len(df) / len(dataset) * 100

    print(f"\n{name}")
    print(f"資料筆數：{len(df):,}")
    print(f"資料占比：{ratio:.2f}%")
    print(f"車站數量：{df['station_code'].nunique()}")
    print(f"開始日期：{df['date'].min().date()}")
    print(f"結束日期：{df['date'].max().date()}")
    print(f"空值數量：{df.isna().sum().sum()}")
    print(f"欄位數量：{len(df.columns)}")


print("\n========== 資料集切分結果 ==========")

show_summary("訓練集（Train）", train)
show_summary("驗證集（Validation）", validation)
show_summary("測試集（Test）", test)

print("\n========== 最終檢查 ==========")
print(f"建模資料總筆數：{len(dataset):,}")
print(f"資料空值總數：{missing_count}")
print("資料集日期重疊檢查：通過")
print("資料集切分完成！")
print(f"輸出位置：{OUTPUT_DIR}")