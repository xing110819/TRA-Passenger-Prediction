from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. 路徑與模型設定
BASE_DIR = Path(__file__).resolve().parent
SPLIT_DIR = BASE_DIR / "data" / "splits"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

BASE_FEATURES = [
    "station_code", "month", "day", "weekday", "is_day_off",
    "is_weekend", "is_makeup_workday", "holiday_length",
    "is_before_holiday", "is_after_holiday"
]
FEATURES = BASE_FEATURES + ["historical_mean", "recent_year_mean"]
TARGETS = {"entry_count": "entry", "exit_count": "exit"}
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]


# 2. 讀取資料，保留四位數車站代碼
def read_data(path):
    df = pd.read_csv(path, dtype={"station_code": str})
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df["station_code"] = df["station_code"].str.zfill(4)

    required = ["date"] + BASE_FEATURES + list(TARGETS)
    if df[required].isna().any().any():
        raise ValueError(f"{path.name} 有缺失資料")
    if df.duplicated(["date", "station_code"]).any():
        raise ValueError(f"{path.name} 有重複的車站日期")

    return df.sort_values(["date", "station_code"]).reset_index(drop=True)


# 3. 計算歷史平均：車站＋星期 → 車站 → 全部資料
def history_mean(history, frame, target):
    if history.empty:
        raise ValueError("歷史參考資料不可為空")

    station_weekday = history.groupby(
        ["station_code", "weekday"]
    )[target].mean()
    station = history.groupby("station_code")[target].mean()
    global_mean = float(history[target].mean())

    keys = pd.MultiIndex.from_frame(frame[["station_code", "weekday"]])
    values = station_weekday.reindex(keys).to_numpy(dtype=float)
    fallback = frame["station_code"].map(station).to_numpy(dtype=float)

    values = np.where(np.isnan(values), fallback, values)
    return np.where(np.isnan(values), global_mean, values)


# 4. 建立模型輸入特徵（歷史平均及最近一年平均）
def make_features(history, frame, target):
    X = frame[BASE_FEATURES].copy()

    X["historical_mean"] = history_mean(history, frame, target)

    last_year = history["date"].dt.year.max()
    recent = history.loc[history["date"].dt.year == last_year]
    X["recent_year_mean"] = history_mean(recent, frame, target)

    return X[FEATURES]


# 5. 逐年建立殘差訓練集，不能用當年實際人流計算其平均值
def make_training_data(train, target):
    feature_parts = []
    residual_parts = []
    years = sorted(train["date"].dt.year.unique())

    for year in years[1:]:
        history = train.loc[train["date"].dt.year < year]
        current = train.loc[train["date"].dt.year == year]

        X = make_features(history, current, target)

        # 殘差 = 實際人流 - 歷史平均人流
        residual = (
            current[target].to_numpy(dtype=float)
            - X["historical_mean"].to_numpy(dtype=float)
        )

        feature_parts.append(X)
        residual_parts.append(residual)

        print(f"{year} 年殘差訓練資料：{len(current):,} 筆")

    if not feature_parts:
        raise ValueError("至少需要兩個年份的訓練資料")

    return (
        pd.concat(feature_parts, ignore_index=True),
        np.concatenate(residual_parts)
    )


# 6. 評估預測人流
def calculate_metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted))
    }


# 7. 分別訓練進站及出站殘差模型
def train_model(train, validation, target, suffix):
    from catboost import CatBoostRegressor

    print("\n" + "=" * 50)
    print(f"開始訓練：catboost_residual_{suffix}")
    print("=" * 50)

    X_train, y_train = make_training_data(train, target)
    X_val = make_features(train, validation, target)

    actual = validation[target].to_numpy(dtype=float)
    baseline = X_val["historical_mean"].to_numpy(dtype=float)
    y_val = actual - baseline

    print(f"殘差訓練資料筆數：{len(X_train):,}")
    print(f"驗證資料筆數：{len(X_val):,}")
    print(f"輸入特徵數量：{len(FEATURES)}")

    model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="RMSE",
        cat_features=["station_code"],
        one_hot_max_size=300,
        random_seed=42,
        thread_count=4,
        verbose=50,
        allow_writing_files=False
    )

    start = time.perf_counter()
    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        use_best_model=True
    )
    elapsed = time.perf_counter() - start

    correction = model.predict(X_val)
    candidates = []

    # 在驗證集上選擇修正量權重；0 代表單純歷史平均
    for weight in WEIGHTS:
        predicted = np.maximum(baseline + weight * correction, 0)
        metrics = calculate_metrics(actual, predicted)
        candidates.append({
            "target": target,
            "weight": weight,
            **metrics
        })

    best = min(candidates, key=lambda row: (row["rmse"], row["weight"]))
    baseline_metrics = candidates[0]

    model_path = MODEL_DIR / f"catboost_residual_{suffix}.cbm"
    model.save_model(str(model_path))

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.get_feature_importance()
    }).sort_values("importance", ascending=False)

    importance.to_csv(
        RESULT_DIR / f"catboost_residual_{suffix}_importance.csv",
        index=False,
        encoding="utf-8-sig"
    )

    improvement = 100 * (
        baseline_metrics["rmse"] - best["rmse"]
    ) / baseline_metrics["rmse"] if baseline_metrics["rmse"] > 0 else 0.0

    print("\n===== 驗證集權重比較 =====")
    print(pd.DataFrame(candidates).to_string(index=False))
    print(f"最佳修正權重：{best['weight']:.2f}")
    print(f"歷史平均 RMSE：{baseline_metrics['rmse']:.4f}")
    print(f"最佳驗證集 RMSE：{best['rmse']:.4f}")
    print(f"RMSE 改善比例：{improvement:.2f}%")
    print(f"實際保留樹數：{model.tree_count_}")
    print(f"訓練時間：{elapsed:.2f} 秒")
    print(f"模型已保存：{model_path}")

    return candidates, {
        "model": "CatBoost Residual" if best["weight"] > 0 else "Historical Mean",
        "target": target,
        "dataset": "validation",
        "weight": best["weight"],
        "mae": best["mae"],
        "rmse": best["rmse"],
        "r2": best["r2"],
        "baseline_rmse": baseline_metrics["rmse"],
        "rmse_improvement_percent": improvement,
        "tree_count": int(model.tree_count_),
        "training_seconds": elapsed
    }


# 8. 主程式：不讀取 test.csv
def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    train = read_data(SPLIT_DIR / "train.csv")
    validation = read_data(SPLIT_DIR / "validation.csv")

    if train["date"].max() >= validation["date"].min():
        raise ValueError("訓練集與驗證集日期不符合時間順序")

    print(f"原始訓練資料筆數：{len(train):,}")
    print(f"驗證資料筆數：{len(validation):,}")

    all_candidates = []
    best_results = []

    for target, suffix in TARGETS.items():
        candidates, best = train_model(train, validation, target, suffix)
        all_candidates.extend(candidates)
        best_results.append(best)

    pd.DataFrame(all_candidates).to_csv(
        RESULT_DIR / "catboost_residual_weight_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = pd.DataFrame(best_results)
    summary.to_csv(
        RESULT_DIR / "catboost_residual_validation_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    config = {
        "features": FEATURES,
        "baseline": "station_weekday_mean",
        "selection_metric": "validation RMSE",
        "train_start": train["date"].min().strftime("%Y-%m-%d"),
        "train_end": train["date"].max().strftime("%Y-%m-%d"),
        "weights": {row["target"]: row["weight"] for row in best_results}
    }

    (MODEL_DIR / "catboost_residual_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=4),
        encoding="utf-8"
    )

    print("\n===== CatBoost 殘差模型最終驗證成果 =====")
    print(summary.to_string(index=False))
    print("\n模型優化完成！")
    print("模型與權重保存位置：", MODEL_DIR)
    print("評估結果保存位置：", RESULT_DIR)
    print("尚未使用獨立測試集。")


if __name__ == "__main__":
    main()
