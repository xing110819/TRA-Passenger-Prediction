from pathlib import Path
import time
import numpy as np
import pandas as pd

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

# ==============================
# 3. 讀取訓練集及驗證集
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

# 保留車站代碼的前導零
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
print(f"輸入特徵數量：{len(FEATURES)}")

# 檢查空值
if X_train.isna().any().any():
    raise ValueError("訓練集存在空值")

if X_val.isna().any().any():
    raise ValueError("驗證集存在空值")

# ==============================
# 4. 設定模型參數
# ==============================

MODEL_PARAMS = {
    "iterations": 500,
    "depth": 8,
    "learning_rate": 0.05,
    "loss_function": "RMSE",
    "eval_metric": "RMSE",
    "random_seed": 42,
    "task_type": "CPU",
    "thread_count": 4,
    "verbose": 50,
    "allow_writing_files": False
}

results = []

# ==============================
# 5. 模型訓練函式
# ==============================

def train_model(target, model_name):

    print("\n" + "=" * 40)
    print(f"開始訓練：{model_name}")
    print("=" * 40)

    y_train = train[target]
    y_val = validation[target]

    model = CatBoostRegressor(**MODEL_PARAMS)

    start_time = time.perf_counter()

    # 訓練模型，使用驗證集監控表現
    model.fit(
        X_train,
        y_train,
        cat_features=["station_code"],
        eval_set=(X_val, y_val),
        use_best_model=True,
        early_stopping_rounds=50
    )

    training_time = time.perf_counter() - start_time

    # ==============================
    # 6. 驗證集預測與評估
    # ==============================

    predictions = model.predict(X_val)

    # 人流不能是負數
    predictions = np.clip(predictions, 0, None)

    mae = mean_absolute_error(y_val, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    r2 = r2_score(y_val, predictions)

    print("\n===== 驗證集評估結果 =====")
    print(f"模型：{model_name}")
    print(f"MAE：{mae:.4f}")
    print(f"RMSE：{rmse:.4f}")
    print(f"R²：{r2:.4f}")
    print(f"實際保留樹數：{model.tree_count_}")
    print(f"訓練時間：{training_time:.2f} 秒")

    # ==============================
    # 7. 保存訓練好的模型
    # ==============================

    model_path = MODEL_DIR / f"{model_name}.cbm"

    model.save_model(str(model_path))

    print(f"模型已保存：{model_path}")

    # 保存模型評估結果
    results.append({
        "model": "CatBoost",
        "target": target,
        "dataset": "validation",
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "tree_count": model.tree_count_,
        "training_seconds": training_time
    })

    # 保存特徵重要度
    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.get_feature_importance()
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
# 8. 訓練進站人數模型
# ==============================

train_model(
    target="entry_count",
    model_name="catboost_entry"
)

# ==============================
# 9. 訓練出站人數模型
# ==============================

train_model(
    target="exit_count",
    model_name="catboost_exit"
)

# ==============================
# 10. 保存模型評估結果
# ==============================

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "catboost_validation_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== CatBoost 訓練成果 ==========")

print(results_df.to_string(index=False))

print("\n兩個 CatBoost 模型訓練完成！")
print(f"模型保存位置：{MODEL_DIR}")
print(f"評估結果位置：{RESULT_DIR}")