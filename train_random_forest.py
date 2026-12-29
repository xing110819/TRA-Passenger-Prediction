from pathlib import Path
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==============================
# 1. 設定資料及模型路徑
# ==============================

BASE_DIR = Path(__file__).resolve().parent
SPLIT_DIR = BASE_DIR / "data" / "splits"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

# ==============================
# 2. 設定模型輸入特徵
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

CATEGORICAL_FEATURES = ["station_code"]

NUMERIC_FEATURES = [
    feature for feature in FEATURES
    if feature not in CATEGORICAL_FEATURES
]

# ==============================
# 3. 讀取訓練集與驗證集
# ==============================

print("開始讀取訓練資料...")

train = pd.read_csv(
    SPLIT_DIR / "train.csv",
    dtype={"station_code": str},
    encoding="utf-8-sig"
)

validation = pd.read_csv(
    SPLIT_DIR / "validation.csv",
    dtype={"station_code": str},
    encoding="utf-8-sig"
)

# 保留車站代碼前導零
train["station_code"] = (
    train["station_code"].str.zfill(4)
)

validation["station_code"] = (
    validation["station_code"].str.zfill(4)
)

X_train = train[FEATURES]
X_val = validation[FEATURES]

print(f"訓練資料筆數：{len(train):,}")
print(f"驗證資料筆數：{len(validation):,}")
print(f"原始輸入特徵數量：{len(FEATURES)}")

# 檢查資料空值
if X_train.isna().any().any():
    raise ValueError("訓練集存在空值")

if X_val.isna().any().any():
    raise ValueError("驗證集存在空值")

# ==============================
# 4. 設定 Random Forest 參數
# ==============================

MODEL_PARAMS = {
    "n_estimators": 100,
    "max_depth": 18,
    "min_samples_leaf": 3,
    "random_state": 42,
    "n_jobs": 2,
    "verbose": 1
}

results = []

# ==============================
# 5. 建立模型訓練函式
# ==============================

def train_model(target, model_name):

    print("\n" + "=" * 40)
    print(f"開始訓練：{model_name}")
    print("=" * 40)

    y_train = train[target]
    y_val = validation[target]

    # 建立車站代碼 One-Hot Encoding
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "station",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES
            ),
            (
                "calendar",
                "passthrough",
                NUMERIC_FEATURES
            )
        ]
    )

    # 建立 Random Forest 模型
    forest = RandomForestRegressor(
        **MODEL_PARAMS
    )

    # 將資料轉換與模型整合成 Pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("forest", forest)
    ])

    # ==============================
    # 6. 訓練模型
    # ==============================

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = (
        time.perf_counter() - start_time
    )

    # ==============================
    # 7. 驗證集預測與模型評估
    # ==============================

    predictions = model.predict(X_val)

    # 避免預測人數為負數
    predictions = np.clip(
        predictions, 0, None
    )

    mae = mean_absolute_error(
        y_val, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_val, predictions
        )
    )

    r2 = r2_score(
        y_val, predictions
    )

    print("\n===== 驗證集評估結果 =====")
    print(f"模型：{model_name}")
    print(f"MAE：{mae:.4f}")
    print(f"RMSE：{rmse:.4f}")
    print(f"R²：{r2:.4f}")
    print(f"決策樹數量：100")
    print(f"訓練時間：{training_time:.2f} 秒")

    # ==============================
    # 8. 保存完整 Pipeline
    # ==============================

    model_path = (
        MODEL_DIR / f"{model_name}.joblib"
    )

    joblib.dump(
        model,
        model_path,
        compress=3
    )

    model_size = (
        model_path.stat().st_size / 1024 / 1024
    )

    print(f"模型已保存：{model_path}")
    print(f"模型大小：{model_size:.2f} MB")

    # 保存評估結果
    results.append({
        "model": "Random Forest",
        "target": target,
        "dataset": "validation",
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "tree_count": len(
            model.named_steps["forest"].estimators_
        ),
        "training_seconds": training_time
    })

    # ==============================
    # 9. 保存特徵重要度
    # ==============================

    encoded_features = (
        model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    feature_importances = (
        model.named_steps["forest"]
        .feature_importances_
    )

    # 將 One-Hot 後的車站重要度合併
    importance_dict = {
        feature: 0.0
        for feature in FEATURES
    }

    for name, value in zip(
        encoded_features,
        feature_importances
    ):
        if name.startswith("station__"):
            importance_dict[
                "station_code"
            ] += value

        elif name.startswith("calendar__"):
            original_name = name.split(
                "__", 1
            )[1]

            importance_dict[
                original_name
            ] += value

    importance = pd.DataFrame({
        "feature": list(
            importance_dict.keys()
        ),
        "importance": [
            value * 100
            for value in importance_dict.values()
        ]
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        RESULT_DIR / f"{model_name}_importance.csv",
        index=False,
        encoding="utf-8-sig"
    )


# ==============================
# 10. 訓練進站人數模型
# ==============================

train_model(
    target="entry_count",
    model_name="random_forest_entry"
)

# ==============================
# 11. 訓練出站人數模型
# ==============================

train_model(
    target="exit_count",
    model_name="random_forest_exit"
)

# ==============================
# 12. 輸出模型評估成果
# ==============================

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "random_forest_validation_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== Random Forest 訓練成果 ==========")

print(results_df.to_string(index=False))

print("\n兩個 Random Forest 模型訓練完成！")
print(f"模型保存位置：{MODEL_DIR}")
print(f"評估結果位置：{RESULT_DIR}")