
from pathlib import Path
import json
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

# ==================================
# 1. 讀取已清理的旅運資料
# ==================================

df = pd.read_csv(
    DATA / "cleaned.csv",
    dtype={"station_code": str},
    parse_dates=["date"]
)

print("原始有效資料：", len(df))

# 使用 2022 年以後的資料
df = df[df["date"] >= "2022-01-01"].copy()

print("2022 年以後資料：", len(df))


# ==================================
# 2. 讀取政府行事曆
# ==================================

calendar = pd.read_csv(
    DATA / "rawdata" / "calendar.csv",
    dtype={"date": str}
)

calendar["date"] = pd.to_datetime(
    calendar["date"],
    format="%Y%m%d",
    errors="coerce"
)

calendar["is_day_off"] = (
    calendar["isholiday"]
    .str.strip()
    .map({"是": 1, "否": 0})
)

if calendar[["date", "is_day_off"]].isna().any().any():
    raise ValueError("行事曆包含無法辨識的資料")

calendar = calendar[
    ["date", "is_day_off"]
].drop_duplicates()

if calendar["date"].duplicated().any():
    raise ValueError("行事曆有衝突的日期紀錄")


# ==================================
# 3. 建立完整日期表
# ==================================

dates = pd.DataFrame({
    "date": pd.date_range(
        "2018-01-01",
        "2027-12-31"
    )
})

dates = dates.merge(
    calendar,
    on="date",
    how="left",
    validate="one_to_one"
)

# 建立月份、日期及星期特徵
dates["month"] = dates["date"].dt.month
dates["day"] = dates["date"].dt.day
dates["weekday"] = dates["date"].dt.dayofweek

dates["is_weekend"] = (
    dates["weekday"] >= 5
).astype(int)

# 確認週末都有官方行事曆紀錄
if dates.loc[
    dates["is_weekend"] == 1,
    "is_day_off"
].isna().any():
    raise ValueError("部分週末缺少行事曆紀錄")

# 未列出的普通工作日設為 0
dates["is_day_off"] = (
    dates["is_day_off"]
    .fillna(0)
    .astype(int)
)

dates["is_makeup_workday"] = (
    (dates["is_weekend"] == 1)
    & (dates["is_day_off"] == 0)
).astype(int)


# ==================================
# 4. 計算連續假期及假期前後
# ==================================

groups = (
    dates["is_day_off"]
    .ne(dates["is_day_off"].shift())
    .cumsum()
)

dates["holiday_length"] = (
    dates.groupby(groups)["date"]
    .transform("size")
    .where(dates["is_day_off"] == 1, 0)
)

dates["is_before_holiday"] = (
    (dates["is_day_off"] == 0)
    & (dates["is_day_off"].shift(-1) == 1)
).astype(int)

dates["is_after_holiday"] = (
    (dates["is_day_off"] == 0)
    & (dates["is_day_off"].shift(1) == 1)
).astype(int)


# ==================================
# 5. 計算車站資料完整度
# ==================================

expected_days = (
    df["date"].max()
    - pd.Timestamp("2022-01-01")
).days + 1

coverage = (
    df.groupby("station_code")["date"]
    .nunique()
    .reset_index(name="valid_days")
)

# 加入所有官方車站名稱
with open(
    DATA / "rawdata" / "stations.json",
    encoding="utf-8-sig"
) as f:
    stations = pd.DataFrame(json.load(f))

stations = stations[
    ["stationCode", "stationName"]
].rename(columns={
    "stationCode": "station_code",
    "stationName": "station_name"
})

stations["station_code"] = (
    stations["station_code"]
    .astype(str)
    .str.zfill(4)
)

coverage = stations.merge(
    coverage,
    on="station_code",
    how="left"
)

coverage["valid_days"] = (
    coverage["valid_days"].fillna(0).astype(int)
)

coverage["expected_days"] = expected_days

coverage["completeness"] = (
    coverage["valid_days"] / expected_days
)

# 選擇資料完整度至少 95% 的車站
coverage["eligible"] = (
    coverage["completeness"] >= 0.95
)

eligible = coverage.loc[
    coverage["eligible"],
    "station_code"
]

df = df[
    df["station_code"].isin(eligible)
].copy()


# ==================================
# 6. 整合日期特徵與旅運資料
# ==================================

df = df.merge(
    dates,
    on="date",
    how="left",
    validate="many_to_one"
)

if df.isna().any().any():
    raise ValueError("特徵整合後發現空值")


# ==================================
# 7. 儲存資料處理成果
# ==================================

coverage.to_csv(
    DATA / "station_coverage.csv",
    index=False,
    encoding="utf-8-sig"
)

dates.to_csv(
    DATA / "calendar_features.csv",
    index=False,
    encoding="utf-8-sig"
)

df.to_csv(
    DATA / "processed.csv",
    index=False,
    encoding="utf-8-sig"
)

print("特徵工程完成！")
print("符合條件的車站數量：", len(eligible))
print("最終訓練用資料筆數：", len(df))
print("資料空值總數：", df.isna().sum().sum())
print(df.head())
