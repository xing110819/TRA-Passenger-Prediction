from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==============================
# 1. 設定檔案路徑
# ==============================

BASE_DIR = Path(__file__).resolve().parent
SPLIT_DIR = BASE_DIR / "data" / "splits"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--test",
    action="store_true",
    help="執行最終獨立測試集評估"
)
args = parser.parse_args()

# ==============================
# 2. 設定模型特徵及預測目標
# ==============================

FEATURES = [
    "station_code",
    "month",
    "day",
    "weekday",
    "is_day_off",
    "is_weekend",
    "is_makeup_workday",
    "holiday_length",
    "is_before_holiday",
    "is_after_holiday"
]

TARGETS = {
    "entry": "entry_count",
    "exit": "exit_count"
}

# ==============================
# 3. 讀取資料集
# ==============================

def load_data(filename):

    df = pd.read_csv(
        SPLIT_DIR / filename,
        dtype={"station_code": str},
        encoding="utf-8-sig"
    )

    df["station_code"] = (
        df["station_code"].str.zfill(4)
    )

    df["date"] = pd.to_datetime(
        df["date"]
    )

    return df


train = load_data("train.csv")
validation = load_data("validation.csv")

# ==============================
# 4. 載入已訓練模型
# ==============================

print("開始載入模型...")

models = {}

for direction in TARGETS:

    catboost = CatBoostRegressor()

    catboost.load_model(
        str(
            MODEL_DIR /
            f"catboost_{direction}.cbm"
        )
    )

    forest = joblib.load(
        MODEL_DIR /
        f"random_forest_{direction}.joblib"
    )

    models[("CatBoost", direction)] = catboost

    models[("Random Forest", direction)] = forest

print("四個模型載入成功！")

# ==============================
# 5. 建立歷史平均基準
# ==============================

def baseline_predict(df, target):

    # 僅使用訓練集計算各車站同星期平均值
    weekday_mean = (
        train.groupby(
            ["station_code", "weekday"]
        )[target]
        .mean()
    )

    station_mean = (
        train.groupby(
            "station_code"
        )[target]
        .mean()
    )

    keys = pd.MultiIndex.from_frame(
        df[["station_code", "weekday"]]
    )

    predictions = pd.Series(
        weekday_mean.reindex(keys).to_numpy(),
        index=df.index
    )

    # 若找不到同星期資料，使用車站平均值
    predictions = predictions.fillna(
        df["station_code"].map(station_mean)
    )

    # 最後使用訓練集整體平均值補足
    predictions = predictions.fillna(
        train[target].mean()
    )

    return predictions.to_numpy()

# ==============================
# 6. 計算模型評估指標
# ==============================

def calculate_metrics(
    model_name,
    target,
    dataset_name,
    actual,
    predictions
):

    predictions = np.clip(
        predictions, 0, None
    )

    return {
        "model": model_name,
        "target": target,
        "dataset": dataset_name,
        "mae": mean_absolute_error(
            actual, predictions
        ),
        "rmse": np.sqrt(
            mean_squared_error(
                actual, predictions
            )
        ),
        "r2": r2_score(
            actual, predictions
        )
    }

# ==============================
# 7. 評估指定資料集
# ==============================

def evaluate_dataset(df, dataset_name):

    print(f"\n開始評估：{dataset_name}")
    print(f"資料筆數：{len(df):,}")

    metrics = []

    predictions_df = df[
        [
            "date",
            "station_code",
            "station_name",
            "entry_count",
            "exit_count"
        ]
    ].copy()

    for direction, target in TARGETS.items():

        actual = df[target]

        for model_name in [
            "CatBoost",
            "Random Forest"
        ]:

            model = models[
                (model_name, direction)
            ]

            predictions = model.predict(
                df[FEATURES]
            )

            predictions = np.clip(
                predictions, 0, None
            )

            column_name = (
                model_name.lower()
                .replace(" ", "_")
                + "_"
                + direction
            )

            predictions_df[column_name] = (
                predictions
            )

            metrics.append(
                calculate_metrics(
                    model_name,
                    target,
                    dataset_name,
                    actual,
                    predictions
                )
            )

        # 歷史平均值基準
        baseline = baseline_predict(
            df, target
        )

        predictions_df[
            f"baseline_{direction}"
        ] = baseline

        metrics.append(
            calculate_metrics(
                "Historical Mean",
                target,
                dataset_name,
                actual,
                baseline
            )
        )

    return pd.DataFrame(metrics), predictions_df

# ==============================
# 8. 繪製模型比較圖
# ==============================

def plot_comparison(metrics_df, name):

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    for ax, metric in zip(
        axes, ["mae", "rmse", "r2"]
    ):

        table = metrics_df.pivot(
            index="target",
            columns="model",
            values=metric
        )

        if len(table) == 2:
            table = table.reindex([
                "entry_count",
                "exit_count"
            ])

        table.index = [
            "Entry" if x == "entry_count"
            else "Exit"
            for x in table.index
        ]

        table.plot(
            kind="bar",
            ax=ax,
            rot=0
        )

        ax.set_title(metric.upper())
        ax.set_xlabel("Passenger Flow")
        ax.grid(axis="y", alpha=0.3)

        if metric in ["mae", "rmse"]:
            ax.set_ylabel("Passengers")
        else:
            ax.axhline(
                0, color="gray", linewidth=1
            )

    fig.suptitle(
        f"{name.title()} Model Comparison"
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR /
        f"{name}_model_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

# ==============================
# 9. 驗證集模型比較
# ==============================

val_metrics, _ = evaluate_dataset(
    validation,
    "validation"
)

val_metrics.to_csv(
    RESULT_DIR / "validation_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 驗證集模型比較 =====")
print(val_metrics.to_string(index=False))

plot_comparison(
    val_metrics,
    "validation"
)

# ==============================
# 10. 依驗證集 RMSE 選擇模型
# ==============================

selected = {}

for direction, target in TARGETS.items():

    candidates = val_metrics[
        (val_metrics["target"] == target)
        & (
            val_metrics["model"]
            .isin(["CatBoost", "Random Forest"])
        )
    ]

    best = candidates.loc[
        candidates["rmse"].idxmin()
    ]

    selected[direction] = best["model"]

selection_df = pd.DataFrame([
    {
        "target": TARGETS[direction],
        "selected_model": model_name,
        "selection_metric": "validation RMSE"
    }
    for direction, model_name in selected.items()
])

selection_df.to_csv(
    RESULT_DIR / "model_selection.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== 模型選擇結果 =====")
print(selection_df.to_string(index=False))

# ==============================
# 11. 獨立測試集評估
# ==============================

if args.test:

    test = load_data("test.csv")

    test_metrics, test_predictions = (
        evaluate_dataset(test, "test")
    )

    test_metrics.to_csv(
        RESULT_DIR / "test_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    test_predictions.to_csv(
        RESULT_DIR / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== 最終測試集評估 =====")
    print(test_metrics.to_string(index=False))

    plot_comparison(
        test_metrics, "test"
    )

    # ==============================
    # 12. 實際值與預測值趨勢比較
    # ==============================

    # 優先選擇臺南站作為展示案例
    station_rows = train[
        train["station_name"].isin(
            ["臺南", "台南"]
        )
    ]

    if station_rows.empty:

        station_code = (
            train["station_code"]
            .sort_values()
            .iloc[0]
        )

    else:

        station_code = (
            station_rows["station_code"]
            .iloc[0]
        )

    station_data = test_predictions[
        test_predictions["station_code"]
        == station_code
    ].sort_values("date")

    if not station_data.empty:

        fig, axes = plt.subplots(
            2, 1,
            figsize=(14, 8),
            sharex=True
        )

        for ax, direction in zip(
            axes, TARGETS
        ):

            target = TARGETS[direction]

            model_name = selected[direction]

            prediction_column = (
                model_name.lower()
                .replace(" ", "_")
                + "_"
                + direction
            )

            ax.plot(
                station_data["date"],
                station_data[target],
                label="Actual",
                linewidth=1.5
            )

            ax.plot(
                station_data["date"],
                station_data[
                    prediction_column
                ],
                label=model_name,
                linewidth=1.5
            )

            ax.set_title(
                f"{direction.title()} Passenger Flow"
            )

            ax.set_ylabel("Passengers")
            ax.legend()
            ax.grid(alpha=0.3)

        fig.suptitle(
            f"Station {station_code}: "
            "Actual vs Predicted"
        )

        plt.tight_layout()

        plt.savefig(
            RESULT_DIR /
            "test_actual_vs_predicted.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

    print("\n最終測試集評估完成！")

else:

    print("\n驗證集比較完成！")
    print("尚未使用獨立測試集。")
    print("確認模型選擇後，再加上 --test 執行。")

print(f"結果保存位置：{RESULT_DIR}")