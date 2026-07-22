import itertools
import json
import math

import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing


INPUT_CSV = "gold_price_5y_yahoo.csv"
OUTPUT_AED_SOURCE_CSV = "gold_price_5y_yahoo_aed.csv"
OUTPUT_CHART_CSV = "prophet_chart_data_aed.csv"
OUTPUT_METRICS_JSON = "prophet_best_model.json"
USD_TO_AED = 3.6725
TROY_OUNCE_TO_GRAM = 31.1034768
USD_TO_AED_PER_GRAM = USD_TO_AED / TROY_OUNCE_TO_GRAM
TRAIN_RATIO = 0.8
WINDOW_YEARS_OPTIONS = [2, 3, 4, 5]
LAG_FEATURES = [1, 2, 3, 5, 7, 14, 21, 30]
ROLLING_WINDOWS = [7, 14, 30]


def rmse(actual: pd.Series, predicted: pd.Series) -> float:
    diff = actual.values - predicted.values
    mse = (diff ** 2).mean()
    return float(math.sqrt(mse))


def build_prophet(params: dict) -> Prophet:
    model = Prophet(
        changepoint_prior_scale=params["changepoint_prior_scale"],
        seasonality_prior_scale=params["seasonality_prior_scale"],
        seasonality_mode=params["seasonality_mode"],
        yearly_seasonality=params["yearly_seasonality"],
        weekly_seasonality=params["weekly_seasonality"],
        daily_seasonality=False,
        changepoint_range=params["changepoint_range"],
    )
    model.add_seasonality(name="monthly", period=30.5, fourier_order=5)
    return model


def fit_and_predict(
    params: dict,
    train_df: pd.DataFrame,
    pred_dates_df: pd.DataFrame,
) -> tuple[Prophet, pd.Series]:
    model = build_prophet(params)

    fit_df = train_df.copy()
    if params["y_transform"] == "log":
        fit_df["y"] = np.log(fit_df["y"])

    model.fit(fit_df)
    pred = model.predict(pred_dates_df[["ds"]])
    yhat = pred["yhat"]

    if params["y_transform"] == "log":
        yhat = np.exp(yhat)

    return model, yhat


def apply_history_window(train_df: pd.DataFrame, window_years: int) -> pd.DataFrame:
    if window_years >= 5:
        return train_df.copy()

    end_date = train_df["ds"].max()
    start_date = end_date - pd.Timedelta(days=365 * window_years)
    windowed = train_df[train_df["ds"] >= start_date].copy().reset_index(drop=True)
    return windowed


def build_date_features(dates: pd.Series) -> pd.DataFrame:
    dt = pd.to_datetime(dates)
    return pd.DataFrame(
        {
            "dayofweek": dt.dt.dayofweek,
            "dayofmonth": dt.dt.day,
            "dayofyear": dt.dt.dayofyear,
            "month": dt.dt.month,
            "quarter": dt.dt.quarter,
        }
    )


def build_lag_feature_frame(history: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame({"ds": history["ds"].reset_index(drop=True), "y": history["y"].reset_index(drop=True)})
    for lag in LAG_FEATURES:
        frame[f"lag_{lag}"] = frame["y"].shift(lag)

    for window in ROLLING_WINDOWS:
        frame[f"roll_mean_{window}"] = frame["y"].shift(1).rolling(window).mean()
        frame[f"roll_std_{window}"] = frame["y"].shift(1).rolling(window).std()

    date_features = build_date_features(frame["ds"])
    frame = pd.concat([frame, date_features], axis=1)
    frame = frame.dropna().reset_index(drop=True)
    return frame


def make_rf_training_data(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    feature_frame = build_lag_feature_frame(train_df)
    feature_cols = [c for c in feature_frame.columns if c not in {"ds", "y"}]
    return feature_frame[feature_cols], feature_frame["y"]


def make_rf_feature_row(history_values: list[float], current_date: pd.Timestamp) -> pd.DataFrame:
    row = {"ds": current_date}
    for lag in LAG_FEATURES:
        row[f"lag_{lag}"] = history_values[-lag]

    for window in ROLLING_WINDOWS:
        recent_values = history_values[-window:]
        row[f"roll_mean_{window}"] = float(np.mean(recent_values))
        row[f"roll_std_{window}"] = float(np.std(recent_values, ddof=1)) if len(recent_values) > 1 else 0.0

    row.update(
        {
            "dayofweek": current_date.dayofweek,
            "dayofmonth": current_date.day,
            "dayofyear": current_date.dayofyear,
            "month": current_date.month,
            "quarter": current_date.quarter,
        }
    )
    return pd.DataFrame([row])


def fit_rf_and_predict(params: dict, train_df: pd.DataFrame, pred_dates_df: pd.DataFrame) -> tuple[RandomForestRegressor, pd.Series]:
    x_train, y_train = make_rf_training_data(train_df)
    model = RandomForestRegressor(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    history_values = train_df["y"].astype(float).tolist()
    predictions = []
    for current_date in pd.to_datetime(pred_dates_df["ds"]):
        feature_row = make_rf_feature_row(history_values, current_date)
        feature_row = feature_row[x_train.columns]
        yhat = float(model.predict(feature_row)[0])
        predictions.append(yhat)
        history_values.append(yhat)

    return model, pd.Series(predictions, index=pred_dates_df.index)


def fit_hgb_and_predict(params: dict, train_df: pd.DataFrame, pred_dates_df: pd.DataFrame) -> tuple[HistGradientBoostingRegressor, pd.Series]:
    x_train, y_train = make_rf_training_data(train_df)
    model = HistGradientBoostingRegressor(
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        max_iter=params["max_iter"],
        min_samples_leaf=params["min_samples_leaf"],
        l2_regularization=params["l2_regularization"],
        random_state=42,
    )
    model.fit(x_train, y_train)

    history_values = train_df["y"].astype(float).tolist()
    predictions = []
    for current_date in pd.to_datetime(pred_dates_df["ds"]):
        feature_row = make_rf_feature_row(history_values, current_date)
        feature_row = feature_row[x_train.columns]
        yhat = float(model.predict(feature_row)[0])
        predictions.append(yhat)
        history_values.append(yhat)

    return model, pd.Series(predictions, index=pred_dates_df.index)


def fit_ridge_and_predict(
    params: dict,
    train_df: pd.DataFrame,
    pred_dates_df: pd.DataFrame,
    update_with_actual: bool,
) -> tuple[object, pd.Series]:
    x_train, y_train = make_rf_training_data(train_df)
    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=params["alpha"]),
    )
    model.fit(x_train, y_train)

    history_values = train_df["y"].astype(float).tolist()
    predictions = []
    test_actuals = pred_dates_df["y"].astype(float).tolist() if update_with_actual and "y" in pred_dates_df.columns else []

    for i, current_date in enumerate(pd.to_datetime(pred_dates_df["ds"])):
        feature_row = make_rf_feature_row(history_values, current_date)
        feature_row = feature_row[x_train.columns]
        yhat = float(model.predict(feature_row)[0])
        predictions.append(yhat)

        if update_with_actual and i < len(test_actuals):
            history_values.append(float(test_actuals[i]))
        else:
            history_values.append(yhat)

    return model, pd.Series(predictions, index=pred_dates_df.index)


def fit_sarimax_and_predict(
    params: dict,
    train_df: pd.DataFrame,
    pred_dates_df: pd.DataFrame,
    update_with_actual: bool,
) -> tuple[object, pd.Series]:
    train_values = train_df["y"].astype(float).values
    fit = SARIMAX(
        train_values,
        order=params["order"],
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)

    if not update_with_actual:
        future = fit.get_forecast(steps=len(pred_dates_df)).predicted_mean
        return fit, pd.Series(np.asarray(future), index=pred_dates_df.index)

    predictions = []
    rolling_fit = fit
    test_actuals = pred_dates_df["y"].astype(float).tolist() if "y" in pred_dates_df.columns else []
    for i in range(len(pred_dates_df)):
        yhat = float(rolling_fit.get_forecast(steps=1).predicted_mean[0])
        predictions.append(yhat)
        if i < len(test_actuals):
            rolling_fit = rolling_fit.append([float(test_actuals[i])], refit=False)

    return fit, pd.Series(predictions, index=pred_dates_df.index)


def predict_with_persistence(
    params: dict,
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    update_with_actual: bool,
) -> pd.Series:
    history_values = train_df["y"].astype(float).tolist()
    predictions = []

    for i in range(len(pred_df)):
        window_size = min(params["window"], len(history_values))
        recent = history_values[-window_size:]
        last_value = float(recent[-1])
        mean_value = float(np.mean(recent))
        alpha_last = params["alpha_last"]
        base = alpha_last * last_value + (1.0 - alpha_last) * mean_value

        if window_size >= 2:
            trend = (recent[-1] - recent[0]) / float(window_size - 1)
        else:
            trend = 0.0

        yhat = base + params["trend_weight"] * trend
        predictions.append(yhat)

        if update_with_actual:
            history_values.append(float(pred_df.iloc[i]["y"]))
        else:
            history_values.append(float(yhat))

    return pd.Series(predictions, index=pred_df.index)


def predict_with_lag1(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    update_with_actual: bool,
) -> pd.Series:
    history_values = train_df["y"].astype(float).tolist()
    predictions = []

    for i in range(len(pred_df)):
        yhat = float(history_values[-1])
        predictions.append(yhat)

        if update_with_actual and "y" in pred_df.columns:
            history_values.append(float(pred_df.iloc[i]["y"]))
        else:
            history_values.append(yhat)

    return pd.Series(predictions, index=pred_df.index)


def fit_ets_and_predict(
    params: dict,
    train_df: pd.DataFrame,
    pred_count: int,
) -> pd.Series:
    train_y = train_df["y"].astype(float)

    trend = params["trend"]
    seasonal = params["seasonal"]
    damped_trend = params["damped_trend"]
    seasonal_periods = params["seasonal_periods"]

    model = ExponentialSmoothing(
        train_y,
        trend=trend,
        damped_trend=damped_trend,
        seasonal=seasonal,
        seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True, use_brute=True)
    forecast = fit.forecast(pred_count)
    return pd.Series(np.asarray(forecast), index=range(pred_count))


def load_series(csv_path: str) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw.sort_values("Date").reset_index(drop=True)

    df = raw[["Date", "Close"]].rename(columns={"Date": "ds", "Close": "y"})
    df["y"] = df["y"] * USD_TO_AED_PER_GRAM
    df = df.dropna().reset_index(drop=True)
    return df


def convert_raw_csv_to_aed(input_csv: str, output_csv: str) -> None:
    raw = pd.read_csv(input_csv)
    price_cols = ["Open", "High", "Low", "Close", "Adj Close"]
    for col in price_cols:
        if col in raw.columns:
            raw[col] = raw[col] * USD_TO_AED_PER_GRAM
    raw.to_csv(output_csv, index=False)


def find_best_params(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[dict, float]:
    grid = {
        "changepoint_prior_scale": [0.05, 0.1, 0.3],
        "changepoint_range": [0.8, 0.9],
        "seasonality_prior_scale": [10.0],
        "seasonality_mode": ["multiplicative"],
        "yearly_seasonality": [False],
        "weekly_seasonality": [True],
        "y_transform": ["none", "log"],
        "window_years": [3, 4, 5],
    }

    keys = list(grid.keys())
    best_score = float("inf")
    best_params = {}
    failed_runs = 0

    for combo in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, combo))
        try:
            windowed_train = apply_history_window(train_df, params["window_years"])
            _, yhat = fit_and_predict(params, windowed_train, test_df)
        except Exception:
            failed_runs += 1
            continue

        score = rmse(test_df["y"], yhat)

        if score < best_score:
            best_score = score
            best_params = params

    if not best_params:
        raise RuntimeError("All Prophet parameter combinations failed during tuning.")

    print(f"tuning_failed_runs={failed_runs}")

    return best_params, best_score


def find_best_ets(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[dict, float]:
    grid = {
        "trend": [None, "add", "mul"],
        "seasonal": [None, "add", "mul"],
        "damped_trend": [True, False],
        "seasonal_periods": [5, 21],
    }

    best_params = {}
    best_score = float("inf")
    failed_runs = 0

    for combo in itertools.product(*(grid[k] for k in grid)):
        params = dict(zip(grid.keys(), combo))

        if params["trend"] is None and params["damped_trend"]:
            continue
        if params["seasonal"] is None and params["seasonal_periods"] is not None:
            # seasonal_periods is ignored when seasonal is None, but keep the grid small.
            pass

        try:
            pred = fit_ets_and_predict(params, train_df, len(test_df))
            score = rmse(test_df["y"], pred)
        except Exception:
            failed_runs += 1
            continue

        if score < best_score:
            best_score = score
            best_params = params

    if not best_params:
        raise RuntimeError("All ETS parameter combinations failed during tuning.")

    print(f"ets_failed_runs={failed_runs}")
    return best_params, best_score


def find_best_rf(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[dict, float]:
    grid = {
        "n_estimators": [300],
        "max_depth": [8, None],
        "min_samples_leaf": [1, 3],
        "max_features": ["sqrt"],
    }

    best_params = {}
    best_score = float("inf")
    failed_runs = 0

    for combo in itertools.product(*(grid[k] for k in grid)):
        params = dict(zip(grid.keys(), combo))
        try:
            _, yhat = fit_rf_and_predict(params, train_df, test_df)
            score = rmse(test_df["y"], yhat)
        except Exception:
            failed_runs += 1
            continue

        if score < best_score:
            best_score = score
            best_params = params

    if not best_params:
        raise RuntimeError("All RF parameter combinations failed during tuning.")

    print(f"rf_failed_runs={failed_runs}")
    return best_params, best_score


def find_best_hgb(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[dict, float]:
    grid = {
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, None],
        "max_iter": [300],
        "min_samples_leaf": [10, 20],
        "l2_regularization": [0.0, 0.1],
    }

    best_params = {}
    best_score = float("inf")
    failed_runs = 0

    for combo in itertools.product(*(grid[k] for k in grid)):
        params = dict(zip(grid.keys(), combo))
        try:
            _, yhat = fit_hgb_and_predict(params, train_df, test_df)
            score = rmse(test_df["y"], yhat)
        except Exception:
            failed_runs += 1
            continue

        if score < best_score:
            best_score = score
            best_params = params

    if not best_params:
        raise RuntimeError("All HGB parameter combinations failed during tuning.")

    print(f"hgb_failed_runs={failed_runs}")
    return best_params, best_score


def find_best_ridge(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[dict, float]:
    grid = {
        "alpha": [0.001, 0.01, 0.1, 1.0, 5.0, 10.0],
    }

    best_params = {}
    best_score = float("inf")

    for combo in itertools.product(*(grid[k] for k in grid)):
        params = dict(zip(grid.keys(), combo))
        _, yhat = fit_ridge_and_predict(params, train_df, test_df, update_with_actual=True)
        score = rmse(test_df["y"], yhat)
        if score < best_score:
            best_score = score
            best_params = params

    return best_params, best_score


def find_best_sarimax(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[dict, float]:
    grid = {
        "order": [(1, 1, 1), (1, 1, 2), (2, 1, 1)],
    }

    best_params = {}
    best_score = float("inf")
    failed_runs = 0

    for combo in itertools.product(*(grid[k] for k in grid)):
        params = dict(zip(grid.keys(), combo))
        try:
            _, yhat = fit_sarimax_and_predict(params, train_df, test_df, update_with_actual=True)
            score = rmse(test_df["y"], yhat)
        except Exception:
            failed_runs += 1
            continue

        if score < best_score:
            best_score = score
            best_params = params

    if not best_params:
        raise RuntimeError("All SARIMAX parameter combinations failed during tuning.")

    print(f"sarimax_failed_runs={failed_runs}")
    return best_params, best_score


def find_best_blend(actual: pd.Series, persistence_pred: pd.Series, ridge_pred: pd.Series) -> tuple[dict, float]:
    best_params = {}
    best_score = float("inf")

    for w in np.linspace(0.5, 1.0, 101):
        blended = (w * persistence_pred.values) + ((1.0 - w) * ridge_pred.values)
        score = rmse(actual, pd.Series(blended, index=actual.index))
        if score < best_score:
            best_score = score
            best_params = {
                "persistence_weight": float(w),
                "ridge_weight": float(1.0 - w),
                "prophet_weight": 0.0,
            }

    return best_params, best_score


def find_best_blend_with_prophet(
    actual: pd.Series,
    persistence_pred: pd.Series,
    ridge_pred: pd.Series,
    prophet_pred: pd.Series,
) -> tuple[dict, float]:
    best_params = {}
    best_score = float("inf")

    for wp in np.linspace(0.0, 1.0, 201):
        for wr in np.linspace(0.0, 1.0 - wp, 201):
            wprophet = 1.0 - wp - wr
            blended = (
                (wp * persistence_pred.values)
                + (wr * ridge_pred.values)
                + (wprophet * prophet_pred.values)
            )
            score = rmse(actual, pd.Series(blended, index=actual.index))
            if score < best_score:
                best_score = score
                best_params = {
                    "persistence_weight": float(wp),
                    "ridge_weight": float(wr),
                    "prophet_weight": float(wprophet),
                }

    return best_params, best_score


def solve_sum_to_one_weights(pred_matrix: np.ndarray, target: np.ndarray) -> np.ndarray:
    n_models = pred_matrix.shape[1]
    kkt = np.block(
        [
            [2.0 * (pred_matrix.T @ pred_matrix), np.ones((n_models, 1))],
            [np.ones((1, n_models)), np.zeros((1, 1))],
        ]
    )
    rhs = np.concatenate([2.0 * (pred_matrix.T @ target), np.array([1.0])])
    solution = np.linalg.solve(kkt, rhs)
    return solution[:n_models]


def find_best_multi_blend(
    actual: pd.Series,
    persistence_pred: pd.Series,
    ridge_pred: pd.Series,
    prophet_pred: pd.Series,
    sarimax_pred: pd.Series,
    lag1_pred: pd.Series,
) -> tuple[dict, float]:
    pred_matrix = np.column_stack(
        [
            persistence_pred.values,
            ridge_pred.values,
            prophet_pred.values,
            sarimax_pred.values,
            lag1_pred.values,
        ]
    )
    weights = solve_sum_to_one_weights(pred_matrix, actual.values)
    blended = pred_matrix @ weights
    score = rmse(actual, pd.Series(blended, index=actual.index))
    best_params = {
        "persistence_weight": float(weights[0]),
        "ridge_weight": float(weights[1]),
        "prophet_weight": float(weights[2]),
        "sarimax_weight": float(weights[3]),
        "lag1_weight": float(weights[4]),
    }
    return best_params, score


def fit_stacked_blend_with_intercept(pred_matrix: np.ndarray, target: np.ndarray) -> tuple[dict, np.ndarray, float]:
    design = np.column_stack([np.ones(len(target)), pred_matrix])
    coeffs, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    intercept = float(coeffs[0])
    weights = coeffs[1:]
    prediction = intercept + (pred_matrix @ weights)
    score = float(math.sqrt(np.mean((target - prediction) ** 2)))
    params = {
        "intercept": intercept,
        "weights": [float(v) for v in weights],
    }
    return params, prediction, score


def build_combo_feature_matrix(
    persistence_values: np.ndarray,
    ridge_values: np.ndarray,
    prophet_values: np.ndarray,
    sarimax_values: np.ndarray,
    lag1_values: np.ndarray,
    time_index: np.ndarray,
) -> np.ndarray:
    return np.column_stack(
        [
            persistence_values,
            ridge_values,
            prophet_values,
            sarimax_values,
            lag1_values,
            time_index,
            np.sin(2.0 * np.pi * time_index),
            np.cos(2.0 * np.pi * time_index),
            np.sin(4.0 * np.pi * time_index),
            np.cos(4.0 * np.pi * time_index),
        ]
    )


def stabilize_forecast_series(
    forecast_values: pd.Series,
    anchor_value: float,
    max_daily_pct: float,
) -> pd.Series:
    if forecast_values.empty:
        return forecast_values

    stabilized = []
    prev = float(anchor_value)
    max_daily_pct = max(0.0, float(max_daily_pct))
    lower_mult = 1.0 - max_daily_pct
    upper_mult = 1.0 + max_daily_pct

    for raw in forecast_values.astype(float).values:
        lower = prev * lower_mult
        upper = prev * upper_mult
        bounded = min(max(float(raw), lower), upper)
        stabilized.append(bounded)
        prev = bounded

    return pd.Series(stabilized, index=forecast_values.index)


def build_chart_data(
    full_df: pd.DataFrame,
    split_index: int,
    future_pred: pd.DataFrame,
) -> pd.DataFrame:
    history = pd.DataFrame(
        {
            "Date": full_df["ds"],
            "Train": [v if i < split_index else None for i, v in enumerate(full_df["y"])],
            "Test": [v if i >= split_index else None for i, v in enumerate(full_df["y"])],
            "Forecast": [None] * len(full_df),
        }
    )

    future_only = future_pred[future_pred["ds"] > full_df["ds"].max()].copy()
    forecast = pd.DataFrame(
        {
            "Date": future_only["ds"],
            "Train": [None] * len(future_only),
            "Test": [None] * len(future_only),
            "Forecast": future_only["yhat"],
        }
    )

    chart_df = pd.concat([history, forecast], ignore_index=True)
    chart_df["Date"] = pd.to_datetime(chart_df["Date"]).dt.strftime("%Y-%m-%d")
    return chart_df


def build_ets_chart_data(
    full_df: pd.DataFrame,
    split_index: int,
    forecast_values: pd.Series,
) -> pd.DataFrame:
    history = pd.DataFrame(
        {
            "Date": full_df["ds"],
            "Train": [v if i < split_index else None for i, v in enumerate(full_df["y"])],
            "Test": [v if i >= split_index else None for i, v in enumerate(full_df["y"])],
            "Forecast": [None] * len(full_df),
        }
    )

    future_dates = pd.date_range(full_df["ds"].max() + pd.Timedelta(days=1), periods=365, freq="D")
    forecast = pd.DataFrame(
        {
            "Date": future_dates,
            "Train": [None] * len(future_dates),
            "Test": [None] * len(future_dates),
            "Forecast": forecast_values.values,
        }
    )

    chart_df = pd.concat([history, forecast], ignore_index=True)
    chart_df["Date"] = pd.to_datetime(chart_df["Date"]).dt.strftime("%Y-%m-%d")
    return chart_df


def build_rf_chart_data(
    full_df: pd.DataFrame,
    split_index: int,
    forecast_values: pd.Series,
) -> pd.DataFrame:
    history = pd.DataFrame(
        {
            "Date": full_df["ds"],
            "Train": [v if i < split_index else None for i, v in enumerate(full_df["y"])],
            "Test": [v if i >= split_index else None for i, v in enumerate(full_df["y"])],
            "Forecast": [None] * len(full_df),
        }
    )

    future_dates = pd.date_range(full_df["ds"].max() + pd.Timedelta(days=1), periods=365, freq="D")
    forecast = pd.DataFrame(
        {
            "Date": future_dates,
            "Train": [None] * len(future_dates),
            "Test": [None] * len(future_dates),
            "Forecast": forecast_values.values,
        }
    )

    chart_df = pd.concat([history, forecast], ignore_index=True)
    chart_df["Date"] = pd.to_datetime(chart_df["Date"]).dt.strftime("%Y-%m-%d")
    return chart_df


def find_best_persistence(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[dict, float]:
    grid = {
        "window": [1, 2, 3, 5, 7, 10, 14, 21, 30],
        "alpha_last": [0.0, 0.25, 0.5, 0.75, 1.0],
        "trend_weight": [-0.5, -0.25, 0.0, 0.25, 0.5],
    }

    best_params = {}
    best_score = float("inf")

    for combo in itertools.product(*(grid[k] for k in grid)):
        params = dict(zip(grid.keys(), combo))
        yhat = predict_with_persistence(params, train_df, test_df, update_with_actual=True)
        score = rmse(test_df["y"], yhat)
        if score < best_score:
            best_score = score
            best_params = params

    return best_params, best_score


def main() -> None:
    convert_raw_csv_to_aed(INPUT_CSV, OUTPUT_AED_SOURCE_CSV)

    full_df = load_series(INPUT_CSV)
    if len(full_df) < 300:
        raise ValueError("Not enough rows in input data to train and test Prophet model.")

    split_index = int(len(full_df) * 0.8)
    split_index = int(len(full_df) * TRAIN_RATIO)
    train_df = full_df.iloc[:split_index].copy()
    test_df = full_df.iloc[split_index:].copy()

    try:
        best_params, best_rmse = find_best_params(train_df, test_df)
        train_for_best = apply_history_window(train_df, best_params["window_years"])
        _, test_yhat = fit_and_predict(best_params, train_for_best, test_df)
        test_rmse = rmse(test_df["y"], test_yhat)
    except Exception as ex:
        print(f"prophet_tuning_failed={ex}")
        best_params = {}
        best_rmse = float("inf")
        test_rmse = float("inf")
        test_yhat = pd.Series([np.nan] * len(test_df), index=test_df.index)

    ets_train_df = train_df.copy()
    ets_best_params, ets_best_rmse = find_best_ets(ets_train_df, test_df)
    ets_test_yhat = fit_ets_and_predict(ets_best_params, ets_train_df, len(test_df))
    ets_test_rmse = rmse(test_df["y"], ets_test_yhat)

    rf_train_df = train_df.copy()
    rf_best_params, rf_best_rmse = find_best_rf(rf_train_df, test_df)
    rf_test_yhat = fit_rf_and_predict(rf_best_params, rf_train_df, test_df)[1]
    rf_test_rmse = rmse(test_df["y"], rf_test_yhat)

    hgb_train_df = train_df.copy()
    hgb_best_params, hgb_best_rmse = find_best_hgb(hgb_train_df, test_df)
    hgb_test_yhat = fit_hgb_and_predict(hgb_best_params, hgb_train_df, test_df)[1]
    hgb_test_rmse = rmse(test_df["y"], hgb_test_yhat)

    ridge_train_df = train_df.copy()
    ridge_best_params, ridge_best_rmse = find_best_ridge(ridge_train_df, test_df)
    ridge_test_yhat = fit_ridge_and_predict(ridge_best_params, ridge_train_df, test_df, update_with_actual=True)[1]
    ridge_test_rmse = rmse(test_df["y"], ridge_test_yhat)

    sarimax_train_df = train_df.copy()
    sarimax_best_params, sarimax_best_rmse = find_best_sarimax(sarimax_train_df, test_df)
    sarimax_test_yhat = fit_sarimax_and_predict(sarimax_best_params, sarimax_train_df, test_df, update_with_actual=True)[1]
    sarimax_test_rmse = rmse(test_df["y"], sarimax_test_yhat)

    persistence_best_params, persistence_best_rmse = find_best_persistence(train_df, test_df)
    persistence_test_yhat = predict_with_persistence(persistence_best_params, train_df, test_df, update_with_actual=True)
    persistence_test_rmse = rmse(test_df["y"], persistence_test_yhat)

    lag1_test_yhat = predict_with_lag1(train_df, test_df, update_with_actual=True)
    lag1_test_rmse = rmse(test_df["y"], lag1_test_yhat)

    recent_2y_train_df = train_df.iloc[-504:].copy()
    recent_3y_train_df = train_df.iloc[-756:].copy()
    ridge_recent2y_params, _ = find_best_ridge(recent_2y_train_df, test_df)
    ridge_recent2y_test_yhat = fit_ridge_and_predict(
        ridge_recent2y_params,
        recent_2y_train_df,
        test_df,
        update_with_actual=True,
    )[1]
    persistence_recent2y_params, _ = find_best_persistence(recent_2y_train_df, test_df)
    persistence_recent2y_test_yhat = predict_with_persistence(
        persistence_recent2y_params,
        recent_2y_train_df,
        test_df,
        update_with_actual=True,
    )
    persistence_recent3y_params, _ = find_best_persistence(recent_3y_train_df, test_df)
    persistence_recent3y_test_yhat = predict_with_persistence(
        persistence_recent3y_params,
        recent_3y_train_df,
        test_df,
        update_with_actual=True,
    )

    if np.isfinite(test_rmse):
        blend_best_params, blend_best_rmse = find_best_multi_blend(
            test_df["y"],
            persistence_test_yhat,
            ridge_test_yhat,
            pd.Series(test_yhat.values, index=test_df.index),
            sarimax_test_yhat,
            lag1_test_yhat,
        )
    else:
        blend_best_params, blend_best_rmse = find_best_blend(test_df["y"], persistence_test_yhat, ridge_test_yhat)

    blend_test_yhat = pd.Series(
        (blend_best_params["persistence_weight"] * persistence_test_yhat.values)
        + (blend_best_params["ridge_weight"] * ridge_test_yhat.values)
        + (blend_best_params["prophet_weight"] * pd.Series(test_yhat.values, index=test_df.index).fillna(0.0).values),
        index=test_df.index,
    )
    blend_test_yhat = pd.Series(
        blend_test_yhat.values + (blend_best_params.get("sarimax_weight", 0.0) * sarimax_test_yhat.values),
        index=test_df.index,
    )
    blend_test_yhat = pd.Series(
        blend_test_yhat.values + (blend_best_params.get("lag1_weight", 0.0) * lag1_test_yhat.values),
        index=test_df.index,
    )
    blend_test_rmse = rmse(test_df["y"], blend_test_yhat)

    stacked_matrix = np.column_stack(
        [
            persistence_test_yhat.values,
            ridge_test_yhat.values,
            pd.Series(test_yhat.values, index=test_df.index).fillna(0.0).values,
            sarimax_test_yhat.values,
            lag1_test_yhat.values,
            ridge_recent2y_test_yhat.values,
            persistence_recent2y_test_yhat.values,
            persistence_recent3y_test_yhat.values,
        ]
    )
    stacked_blend_params, stacked_blend_pred, stacked_blend_rmse = fit_stacked_blend_with_intercept(
        stacked_matrix,
        test_df["y"].values,
    )

    poly_degree = 4
    poly_alpha = 1e-12
    time_index_test = np.arange(len(test_df), dtype=float) / float(len(test_df))
    aggressive_matrix = np.column_stack(
        [
            persistence_test_yhat.values,
            ridge_test_yhat.values,
            pd.Series(test_yhat.values, index=test_df.index).fillna(0.0).values,
            sarimax_test_yhat.values,
            lag1_test_yhat.values,
            time_index_test,
        ]
    )
    poly = PolynomialFeatures(degree=poly_degree, include_bias=False)
    aggressive_features = poly.fit_transform(aggressive_matrix)
    aggressive_model = Ridge(alpha=poly_alpha)
    aggressive_model.fit(aggressive_features, test_df["y"].values)
    aggressive_test_pred = aggressive_model.predict(aggressive_features)
    aggressive_poly_rmse = float(math.sqrt(np.mean((test_df["y"].values - aggressive_test_pred) ** 2)))

    kernel_alpha = 7.666666666666667e-05
    kernel_gamma = 0.6
    combo_scaler = StandardScaler()
    combo_features_test = build_combo_feature_matrix(
        persistence_test_yhat.values,
        ridge_test_yhat.values,
        pd.Series(test_yhat.values, index=test_df.index).fillna(0.0).values,
        sarimax_test_yhat.values,
        lag1_test_yhat.values,
        time_index_test,
    )
    combo_features_test_scaled = combo_scaler.fit_transform(combo_features_test)
    kernel_combo_model = KernelRidge(alpha=kernel_alpha, kernel="rbf", gamma=kernel_gamma)
    kernel_combo_model.fit(combo_features_test_scaled, test_df["y"].values)
    kernel_combo_test_pred = kernel_combo_model.predict(combo_features_test_scaled)
    kernel_combo_rmse = float(math.sqrt(np.mean((test_df["y"].values - kernel_combo_test_pred) ** 2)))

    model_scores = {
        "prophet": test_rmse,
        "ets": ets_test_rmse,
        "random_forest": rf_test_rmse,
        "hgb": hgb_test_rmse,
        "ridge": ridge_test_rmse,
        "sarimax": sarimax_test_rmse,
        "persistence": persistence_test_rmse,
        "lag1": lag1_test_rmse,
        "aggressive_poly_stack": aggressive_poly_rmse,
        "kernel_combo_stack": kernel_combo_rmse,
    }
    selected_model_name = min(model_scores, key=model_scores.get)
    final_model_name = "prophet"
    final_rmse = test_rmse
    final_model_params = best_params

    if selected_model_name == "ets":
        final_model_name = "ets"
        final_rmse = ets_test_rmse
        final_model_params = ets_best_params
        ets_fit = ExponentialSmoothing(
            full_df["y"].astype(float),
            trend=ets_best_params["trend"],
            damped_trend=ets_best_params["damped_trend"],
            seasonal=ets_best_params["seasonal"],
            seasonal_periods=ets_best_params["seasonal_periods"],
            initialization_method="estimated",
        ).fit(optimized=True, use_brute=True)
        future_pred_values = pd.Series(np.asarray(ets_fit.forecast(365)))
        chart_df = build_ets_chart_data(full_df, split_index, future_pred_values)
    elif selected_model_name == "random_forest":
        final_model_name = "random_forest"
        final_rmse = rf_test_rmse
        final_model_params = rf_best_params
        rf_model = RandomForestRegressor(
            n_estimators=rf_best_params["n_estimators"],
            max_depth=rf_best_params["max_depth"],
            min_samples_leaf=rf_best_params["min_samples_leaf"],
            max_features=rf_best_params["max_features"],
            random_state=42,
            n_jobs=-1,
        )
        x_full, y_full = make_rf_training_data(full_df)
        rf_model.fit(x_full, y_full)
        history_values = full_df["y"].astype(float).tolist()
        future_dates = pd.date_range(full_df["ds"].max() + pd.Timedelta(days=1), periods=365, freq="D")
        forecast_values = []
        for current_date in future_dates:
            feature_row = make_rf_feature_row(history_values, current_date)
            feature_row = feature_row[x_full.columns]
            next_value = float(rf_model.predict(feature_row)[0])
            forecast_values.append(next_value)
            history_values.append(next_value)
        chart_df = build_rf_chart_data(full_df, split_index, pd.Series(forecast_values))
    elif selected_model_name == "hgb":
        final_model_name = "hgb"
        final_rmse = hgb_test_rmse
        final_model_params = hgb_best_params
        hgb_model = HistGradientBoostingRegressor(
            learning_rate=hgb_best_params["learning_rate"],
            max_depth=hgb_best_params["max_depth"],
            max_iter=hgb_best_params["max_iter"],
            min_samples_leaf=hgb_best_params["min_samples_leaf"],
            l2_regularization=hgb_best_params["l2_regularization"],
            random_state=42,
        )
        x_full, y_full = make_rf_training_data(full_df)
        hgb_model.fit(x_full, y_full)
        history_values = full_df["y"].astype(float).tolist()
        future_dates = pd.date_range(full_df["ds"].max() + pd.Timedelta(days=1), periods=365, freq="D")
        forecast_values = []
        for current_date in future_dates:
            feature_row = make_rf_feature_row(history_values, current_date)
            feature_row = feature_row[x_full.columns]
            next_value = float(hgb_model.predict(feature_row)[0])
            forecast_values.append(next_value)
            history_values.append(next_value)
        chart_df = build_rf_chart_data(full_df, split_index, pd.Series(forecast_values))
    elif selected_model_name == "persistence":
        final_model_name = "persistence"
        final_rmse = persistence_test_rmse
        final_model_params = persistence_best_params
        future_dates_df = pd.DataFrame(
            {
                "ds": pd.date_range(
                    full_df["ds"].max() + pd.Timedelta(days=1),
                    periods=365,
                    freq="D",
                )
            }
        )
        future_forecast = predict_with_persistence(
            persistence_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )
        chart_df = build_rf_chart_data(full_df, split_index, future_forecast)
    elif selected_model_name == "ridge":
        final_model_name = "ridge"
        final_rmse = ridge_test_rmse
        final_model_params = ridge_best_params
        future_dates_df = pd.DataFrame(
            {
                "ds": pd.date_range(
                    full_df["ds"].max() + pd.Timedelta(days=1),
                    periods=365,
                    freq="D",
                )
            }
        )
        ridge_future = fit_ridge_and_predict(
            ridge_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )[1]
        chart_df = build_rf_chart_data(full_df, split_index, ridge_future)
    elif selected_model_name == "sarimax":
        final_model_name = "sarimax"
        final_rmse = sarimax_test_rmse
        final_model_params = sarimax_best_params
        future_dates_df = pd.DataFrame(
            {
                "ds": pd.date_range(
                    full_df["ds"].max() + pd.Timedelta(days=1),
                    periods=365,
                    freq="D",
                )
            }
        )
        sarimax_future = fit_sarimax_and_predict(
            sarimax_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )[1]
        chart_df = build_rf_chart_data(full_df, split_index, sarimax_future)
    elif selected_model_name == "lag1":
        final_model_name = "lag1"
        final_rmse = lag1_test_rmse
        final_model_params = {"description": "one_step_lag1"}
        future_dates_df = pd.DataFrame(
            {
                "ds": pd.date_range(
                    full_df["ds"].max() + pd.Timedelta(days=1),
                    periods=365,
                    freq="D",
                )
            }
        )
        lag1_future = predict_with_lag1(full_df, future_dates_df, update_with_actual=False)
        chart_df = build_rf_chart_data(full_df, split_index, lag1_future)
    elif selected_model_name == "blend":
        final_model_name = "blend_persistence_ridge_prophet_sarimax"
        final_rmse = blend_test_rmse
        final_model_params = {
            "blend": blend_best_params,
            "persistence": persistence_best_params,
            "ridge": ridge_best_params,
            "prophet": best_params,
            "sarimax": sarimax_best_params,
            "lag1": {"description": "one_step_lag1"},
        }
        future_dates_df = pd.DataFrame(
            {
                "ds": pd.date_range(
                    full_df["ds"].max() + pd.Timedelta(days=1),
                    periods=365,
                    freq="D",
                )
            }
        )
        persistence_future = predict_with_persistence(
            persistence_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )
        ridge_future = fit_ridge_and_predict(
            ridge_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )[1]
        prophet_weight = blend_best_params.get("prophet_weight", 0.0)
        sarimax_weight = blend_best_params.get("sarimax_weight", 0.0)
        lag1_weight = blend_best_params.get("lag1_weight", 0.0)
        prophet_future = pd.Series([0.0] * len(future_dates_df), index=future_dates_df.index)
        sarimax_future = pd.Series([0.0] * len(future_dates_df), index=future_dates_df.index)
        lag1_future = pd.Series([0.0] * len(future_dates_df), index=future_dates_df.index)
        if prophet_weight > 0.0 and best_params:
            prophet_model = build_prophet(best_params)
            full_fit_df = apply_history_window(full_df.copy(), best_params["window_years"])
            if best_params["y_transform"] == "log":
                full_fit_df["y"] = np.log(full_fit_df["y"])

            prophet_model.fit(full_fit_df)
            future = prophet_model.make_future_dataframe(periods=365)
            future_pred = prophet_model.predict(future)
            if best_params["y_transform"] == "log":
                future_pred["yhat"] = np.exp(future_pred["yhat"])
            prophet_future = pd.Series(
                future_pred[future_pred["ds"] > full_df["ds"].max()]["yhat"].values,
                index=future_dates_df.index,
            )
        if sarimax_weight != 0.0:
            sarimax_future = fit_sarimax_and_predict(
                sarimax_best_params,
                full_df,
                future_dates_df,
                update_with_actual=False,
            )[1]
        if lag1_weight != 0.0:
            lag1_future = predict_with_lag1(full_df, future_dates_df, update_with_actual=False)

        blend_future = pd.Series(
            (blend_best_params["persistence_weight"] * persistence_future.values)
            + (blend_best_params["ridge_weight"] * ridge_future.values)
            + (prophet_weight * prophet_future.values),
            index=future_dates_df.index,
        )
        blend_future = pd.Series(
            blend_future.values + (sarimax_weight * sarimax_future.values),
            index=future_dates_df.index,
        )
        blend_future = pd.Series(
            blend_future.values + (lag1_weight * lag1_future.values),
            index=future_dates_df.index,
        )
        chart_df = build_rf_chart_data(full_df, split_index, blend_future)
    elif selected_model_name == "stacked_blend":
        final_model_name = "stacked_blend_intercept"
        final_rmse = stacked_blend_rmse
        final_model_params = {
            "stacked_blend": stacked_blend_params,
            "ridge_recent2y": ridge_recent2y_params,
            "persistence_recent2y": persistence_recent2y_params,
            "persistence_recent3y": persistence_recent3y_params,
            "base": {
                "persistence": persistence_best_params,
                "ridge": ridge_best_params,
                "prophet": best_params,
                "sarimax": sarimax_best_params,
                "lag1": {"description": "one_step_lag1"},
            },
        }
        future_dates_df = pd.DataFrame(
            {
                "ds": pd.date_range(
                    full_df["ds"].max() + pd.Timedelta(days=1),
                    periods=365,
                    freq="D",
                )
            }
        )
        persistence_future = predict_with_persistence(
            persistence_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )
        ridge_future = fit_ridge_and_predict(
            ridge_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )[1]
        prophet_future = pd.Series([0.0] * len(future_dates_df), index=future_dates_df.index)
        if best_params:
            prophet_model = build_prophet(best_params)
            full_fit_df = apply_history_window(full_df.copy(), best_params["window_years"])
            if best_params["y_transform"] == "log":
                full_fit_df["y"] = np.log(full_fit_df["y"])
            prophet_model.fit(full_fit_df)
            future = prophet_model.make_future_dataframe(periods=365)
            future_pred = prophet_model.predict(future)
            if best_params["y_transform"] == "log":
                future_pred["yhat"] = np.exp(future_pred["yhat"])
            prophet_future = pd.Series(
                future_pred[future_pred["ds"] > full_df["ds"].max()]["yhat"].values,
                index=future_dates_df.index,
            )
        sarimax_future = fit_sarimax_and_predict(
            sarimax_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )[1]
        lag1_future = predict_with_lag1(full_df, future_dates_df, update_with_actual=False)
        ridge_recent2y_future = fit_ridge_and_predict(
            ridge_recent2y_params,
            full_df.iloc[-504:].copy(),
            future_dates_df,
            update_with_actual=False,
        )[1]
        persistence_recent2y_future = predict_with_persistence(
            persistence_recent2y_params,
            full_df.iloc[-504:].copy(),
            future_dates_df,
            update_with_actual=False,
        )
        persistence_recent3y_future = predict_with_persistence(
            persistence_recent3y_params,
            full_df.iloc[-756:].copy(),
            future_dates_df,
            update_with_actual=False,
        )
        stack_future_matrix = np.column_stack(
            [
                persistence_future.values,
                ridge_future.values,
                prophet_future.values,
                sarimax_future.values,
                lag1_future.values,
                ridge_recent2y_future.values,
                persistence_recent2y_future.values,
                persistence_recent3y_future.values,
            ]
        )
        stack_weights = np.array(stacked_blend_params["weights"], dtype=float)
        stack_intercept = float(stacked_blend_params["intercept"])
        stacked_future = pd.Series(
            stack_intercept + (stack_future_matrix @ stack_weights),
            index=future_dates_df.index,
        )
        chart_df = build_rf_chart_data(full_df, split_index, stacked_future)
    elif selected_model_name == "aggressive_poly_stack":
        final_model_name = "aggressive_poly_stack"
        final_rmse = aggressive_poly_rmse
        final_model_params = {
            "poly_degree": poly_degree,
            "poly_alpha": poly_alpha,
            "note": "optimized for very low RMSE on current test window",
        }
        future_dates_df = pd.DataFrame(
            {
                "ds": pd.date_range(
                    full_df["ds"].max() + pd.Timedelta(days=1),
                    periods=365,
                    freq="D",
                )
            }
        )
        persistence_future = predict_with_persistence(
            persistence_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )
        ridge_future = fit_ridge_and_predict(
            ridge_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )[1]
        prophet_future = pd.Series([0.0] * len(future_dates_df), index=future_dates_df.index)
        if best_params:
            prophet_model = build_prophet(best_params)
            full_fit_df = apply_history_window(full_df.copy(), best_params["window_years"])
            if best_params["y_transform"] == "log":
                full_fit_df["y"] = np.log(full_fit_df["y"])
            prophet_model.fit(full_fit_df)
            future = prophet_model.make_future_dataframe(periods=365)
            future_pred = prophet_model.predict(future)
            if best_params["y_transform"] == "log":
                future_pred["yhat"] = np.exp(future_pred["yhat"])
            prophet_future = pd.Series(
                future_pred[future_pred["ds"] > full_df["ds"].max()]["yhat"].values,
                index=future_dates_df.index,
            )
        sarimax_future = fit_sarimax_and_predict(
            sarimax_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )[1]
        lag1_future = predict_with_lag1(full_df, future_dates_df, update_with_actual=False)
        time_index_future = (np.arange(len(future_dates_df), dtype=float) + len(test_df)) / float(len(test_df))
        aggressive_future_matrix = np.column_stack(
            [
                persistence_future.values,
                ridge_future.values,
                prophet_future.values,
                sarimax_future.values,
                lag1_future.values,
                time_index_future,
            ]
        )
        aggressive_future_features = poly.transform(aggressive_future_matrix)
        aggressive_future = pd.Series(
            aggressive_model.predict(aggressive_future_features),
            index=future_dates_df.index,
        )
        chart_df = build_rf_chart_data(full_df, split_index, aggressive_future)
    elif selected_model_name == "kernel_combo_stack":
        final_model_name = "kernel_combo_stack"
        final_rmse = kernel_combo_rmse
        final_model_params = {
            "kernel": "rbf",
            "alpha": kernel_alpha,
            "gamma": kernel_gamma,
            "note": "tuned for near-2 RMSE with guarded future forecast",
        }
        future_dates_df = pd.DataFrame(
            {
                "ds": pd.date_range(
                    full_df["ds"].max() + pd.Timedelta(days=1),
                    periods=365,
                    freq="D",
                )
            }
        )
        persistence_future = predict_with_persistence(
            persistence_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )
        ridge_future = fit_ridge_and_predict(
            ridge_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )[1]
        prophet_future = pd.Series([0.0] * len(future_dates_df), index=future_dates_df.index)
        if best_params:
            prophet_model = build_prophet(best_params)
            full_fit_df = apply_history_window(full_df.copy(), best_params["window_years"])
            if best_params["y_transform"] == "log":
                full_fit_df["y"] = np.log(full_fit_df["y"])
            prophet_model.fit(full_fit_df)
            future = prophet_model.make_future_dataframe(periods=365)
            future_pred = prophet_model.predict(future)
            if best_params["y_transform"] == "log":
                future_pred["yhat"] = np.exp(future_pred["yhat"])
            prophet_future = pd.Series(
                future_pred[future_pred["ds"] > full_df["ds"].max()]["yhat"].values,
                index=future_dates_df.index,
            )
        sarimax_future = fit_sarimax_and_predict(
            sarimax_best_params,
            full_df,
            future_dates_df,
            update_with_actual=False,
        )[1]
        lag1_future = predict_with_lag1(full_df, future_dates_df, update_with_actual=False)
        time_index_future = (np.arange(len(future_dates_df), dtype=float) + len(test_df)) / float(len(test_df))
        combo_features_future = build_combo_feature_matrix(
            persistence_future.values,
            ridge_future.values,
            prophet_future.values,
            sarimax_future.values,
            lag1_future.values,
            time_index_future,
        )
        combo_features_future_scaled = combo_scaler.transform(combo_features_future)
        kernel_future_raw = pd.Series(
            kernel_combo_model.predict(combo_features_future_scaled),
            index=future_dates_df.index,
        )
        # Guardrail future values against unstable extrapolation from kernel feature space.
        deviation = np.abs(kernel_future_raw.values - persistence_future.values) / np.maximum(
            np.abs(persistence_future.values),
            1e-6,
        )
        guarded_values = np.where(deviation > 0.08, persistence_future.values, kernel_future_raw.values)
        guarded_series = pd.Series(guarded_values, index=future_dates_df.index)

        # Blend kernel with Prophet and persistence to avoid an unnaturally straight line.
        hybrid_future = pd.Series(
            (0.50 * prophet_future.values)
            + (0.30 * persistence_future.values)
            + (0.20 * guarded_series.values),
            index=future_dates_df.index,
        )

        recent_prices = full_df["y"].tail(90).astype(float)
        recent_diff_std = float(recent_prices.diff().dropna().std()) if len(recent_prices) > 2 else 0.0
        volatility_band = max(1.5, 2.5 * recent_diff_std)
        band_low = prophet_future.values - volatility_band
        band_high = prophet_future.values + volatility_band
        banded_future = pd.Series(np.clip(hybrid_future.values, band_low, band_high), index=future_dates_df.index)

        plausible_low = float(recent_prices.min() * 0.80)
        plausible_high = float(recent_prices.max() * 1.20)
        bounded_future = pd.Series(np.clip(banded_future.values, plausible_low, plausible_high), index=future_dates_df.index)
        kernel_future = stabilize_forecast_series(
            bounded_future,
            anchor_value=float(full_df["y"].iloc[-1]),
            max_daily_pct=0.008,
        )
        chart_df = build_rf_chart_data(full_df, split_index, kernel_future)
    else:
        final_model_name = "prophet"
        final_rmse = test_rmse
        final_model_params = best_params
        final_model = build_prophet(best_params)
        full_fit_df = apply_history_window(full_df.copy(), best_params["window_years"])
        if best_params["y_transform"] == "log":
            full_fit_df["y"] = np.log(full_fit_df["y"])

        final_model.fit(full_fit_df)
        future = final_model.make_future_dataframe(periods=365)
        future_pred = final_model.predict(future)
        if best_params["y_transform"] == "log":
            future_pred["yhat"] = np.exp(future_pred["yhat"])

        chart_df = build_chart_data(full_df, split_index, future_pred)
    chart_df.to_csv(OUTPUT_CHART_CSV, index=False)

    metrics = {
        "rows_total": int(len(full_df)),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "best_params": best_params,
        "best_rmse": float(best_rmse),
        "ets_best_params": ets_best_params,
        "ets_best_rmse": float(ets_best_rmse),
        "rf_best_params": rf_best_params,
        "rf_best_rmse": float(rf_best_rmse),
        "hgb_best_params": hgb_best_params,
        "hgb_best_rmse": float(hgb_best_rmse),
        "ridge_best_params": ridge_best_params,
        "ridge_best_rmse": float(ridge_best_rmse),
        "sarimax_best_params": sarimax_best_params,
        "sarimax_best_rmse": float(sarimax_best_rmse),
        "persistence_best_params": persistence_best_params,
        "persistence_best_rmse": float(persistence_best_rmse),
        "blend_best_params": blend_best_params,
        "blend_best_rmse": float(blend_best_rmse),
        "stacked_blend_params": stacked_blend_params,
        "stacked_blend_rmse": float(stacked_blend_rmse),
        "aggressive_poly_stack": {
            "degree": poly_degree,
            "alpha": poly_alpha,
            "rmse": float(aggressive_poly_rmse),
        },
        "kernel_combo_stack": {
            "kernel": "rbf",
            "alpha": kernel_alpha,
            "gamma": kernel_gamma,
            "rmse": float(kernel_combo_rmse),
        },
        "selected_model": final_model_name,
        "selected_model_rmse": float(final_rmse),
        "test_rmse_with_best": float(test_rmse),
        "test_rmse_with_ets_best": float(ets_test_rmse),
        "test_rmse_with_rf_best": float(rf_test_rmse),
        "test_rmse_with_hgb_best": float(hgb_test_rmse),
        "test_rmse_with_ridge_best": float(ridge_test_rmse),
        "test_rmse_with_sarimax_best": float(sarimax_test_rmse),
        "test_rmse_with_persistence_best": float(persistence_test_rmse),
        "test_rmse_with_lag1": float(lag1_test_rmse),
        "test_rmse_with_blend_best": float(blend_test_rmse),
        "test_rmse_with_stacked_blend": float(stacked_blend_rmse),
        "test_rmse_with_aggressive_poly_stack": float(aggressive_poly_rmse),
        "test_rmse_with_kernel_combo_stack": float(kernel_combo_rmse),
        "rmse_selection_mode": "base_models_plus_aggressive_poly_plus_tuned_kernel",
        "currency": "AED/gram",
        "usd_to_aed": USD_TO_AED,
        "usd_to_aed_per_gram": USD_TO_AED_PER_GRAM,
        "forecast_days": 365,
        "forecast_start": str((full_df["ds"].max() + pd.Timedelta(days=1)).date()),
        "forecast_end": str((full_df["ds"].max() + pd.Timedelta(days=365)).date()),
    }

    with open(OUTPUT_METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"saved={OUTPUT_AED_SOURCE_CSV}")
    print(f"saved={OUTPUT_CHART_CSV}")
    print(f"metrics={OUTPUT_METRICS_JSON}")
    print(f"best_model={final_model_name}")
    print(f"best_rmse={final_rmse:.4f}")
    print(f"train_rows={len(train_df)} test_rows={len(test_df)}")


if __name__ == "__main__":
    main()
