
from pathlib import Path
from zipfile import ZipFile
import json
import pandas as pd

# 設定原始資料路徑
BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "rawdata"

# 統一不同年度的欄位名稱
COLUMN_MAP = {
    "trnopdate": "date",
    "trn_op_date": "date",
    "stacode": "station_code",
    "sta_code": "station_code",
    "gateincomingcnt": "entry_count",
    "gate_in_coming_cnt": "entry_count",
    "gateoutgoingcnt": "exit_count",
    "gate_out_going_cnt": "exit_count"
}

COLUMNS = [
    "date", "station_code",
    "entry_count", "exit_count"
]


def normalize(df):
    df = df.rename(
        columns=lambda c: COLUMN_MAP.get(
            c.strip().lower(), c
        )
    )
    return df[COLUMNS].copy()


# 1. 讀取 2019 至 2025 年歷史資料
with ZipFile(
    RAW / "historical_20190423_20251231.zip"
) as z:

    csv_files = [
        name for name in z.namelist()
        if name.lower().endswith(".csv")
        and Path(name).name.lower()
        not in ("manifest.csv", "schema.csv")
    ]

    historical = pd.concat([
        normalize(pd.read_csv(
            z.open(name),
            dtype=str,
            encoding="utf-8-sig"
        ))
        for name in csv_files
    ], ignore_index=True)

print("歷史資料筆數：", len(historical))


# 2. 讀取 2026 年資料
with open(
    RAW / "ridership_2026.json",
    encoding="utf-8-sig"
) as f:
    current = normalize(
        pd.DataFrame(json.load(f))
    )

print("2026 年資料筆數：", len(current))


# 3. 合併歷史資料與 2026 年資料
df = pd.concat(
    [historical, current],
    ignore_index=True
)

print("合併資料筆數：", len(df))


# 4. 統一日期與車站代碼格式
df["date"] = pd.to_datetime(
    df["date"].astype("string").str.strip(),
    format="%Y%m%d",
    errors="coerce"
)

df["station_code"] = (
    df["station_code"]
    .astype("string")
    .str.strip()
    .str.zfill(4)
)

# 轉換進站及出站人數為數值
for col in ["entry_count", "exit_count"]:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )


# 5. 檢查並移除無效資料
valid = (
    df[COLUMNS].notna().all(axis=1)
    & df["station_code"].str.fullmatch(
        r"\d{4}", na=False
    )
    & (df["entry_count"] >= 0)
    & (df["exit_count"] >= 0)
)

print("無效資料筆數：", (~valid).sum())

df = df.loc[valid].copy()

# 移除完全相同的重複資料
df = df.drop_duplicates()

if df.duplicated(
    ["date", "station_code"]
).any():
    raise ValueError("發現同站同日的衝突紀錄")


# 6. 讀取車站基本資料
with open(
    RAW / "stations.json",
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
    .astype("string")
    .str.strip()
    .str.zfill(4)
)


# 7. 對應車站代碼與車站名稱
df = df.merge(
    stations,
    on="station_code",
    how="left",
    validate="many_to_one"
)

if df["station_name"].isna().any():
    raise ValueError("有車站代碼無法對應站名")


# 8. 排序並儲存清理後的資料
df = df.sort_values(
    ["date", "station_code"]
)

df.to_csv(
    BASE / "data" / "cleaned.csv",
    index=False,
    encoding="utf-8-sig"
)

print("清理完成！")
print("有效資料筆數：", len(df))
print("車站數量：", df["station_code"].nunique())
print(df.head())
