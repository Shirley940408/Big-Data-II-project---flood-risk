# ...existing code...
import joblib
import numpy as np
import pandas as pd
# ...existing code...


def _validate_min_days(raw_df: pd.DataFrame, min_days: int = 90) -> None:
    """要求每个站点至少 min_days 天新数据。"""
    tmp = raw_df.copy()
    tmp["Datetime"] = pd.to_datetime(tmp["Datetime"], errors="coerce")
    tmp = tmp.dropna(subset=["Datetime"])

    day_count = (
        tmp.assign(_date=tmp["Datetime"].dt.normalize())
           .groupby("Hydro ID")["_date"]
           .nunique()
    )

    bad = day_count[day_count < min_days]
    if not bad.empty:
        detail = ", ".join([f"{k}:{int(v)}d" for k, v in bad.items()])
        raise ValueError(
            f"New data must contain at least {min_days} days per station. "
            f"Too short -> {detail}"
        )


def preprocess_raw(raw_df: pd.DataFrame, bundle: dict, min_days: int = 90) -> pd.DataFrame:
    """
    输入：原始数据（至少 Datetime, Hydro ID, precip）
    输出：与训练时完全对齐的 X
    """
    required = {"Datetime", "Hydro ID", "precip"}
    miss = required - set(raw_df.columns)
    if miss:
        raise ValueError(f"Missing required columns: {sorted(miss)}")

    # 新增：90天最小长度校验
    _validate_min_days(raw_df, min_days=min_days)

    df = raw_df.copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    df = df.dropna(subset=["Datetime"]).sort_values(["Hydro ID", "Datetime"])
    # ...existing code...


def predict_from_raw(raw_df: pd.DataFrame, pkl_path: str, min_days: int = 90) -> np.ndarray:
    bundle = joblib.load(pkl_path)
    model = bundle["model"]
    X = preprocess_raw(raw_df, bundle, min_days=min_days)
    return model.predict(X)


if __name__ == "__main__":
    # 示例
    df_new = pd.read_csv("new_data.csv")  # 需要列: Datetime, Hydro ID, precip
    preds = predict_from_raw(df_new, "artifacts/cb_tplus1d_7d_only.pkl", min_days=90)
    print("pred shape:", preds.shape)
    print("first 5:", preds[:5])
# ...existing code...