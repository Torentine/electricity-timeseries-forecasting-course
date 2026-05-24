import json
from pathlib import Path


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip() + "\n"}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip() + "\n",
    }


cells = [
    md(
        """
# Итоговое задание по анализу временных рядов

Датасет: **Electricity Consumption and Production Data**. Целевая переменная: `Consumption`, почасовое потребление электроэнергии. Для итогового пайплайна ряд агрегируется до дневного среднего значения: это ускоряет эксперименты и делает результаты проще для отчета.
"""
    ),
    md(
        """
## 0. Импорт библиотек и конфигурация

Используются `pandas` и `numpy`, которые доступны локально. Пакеты `statsforecast`, `mlforecast`, `neuralforecast` проверяются отдельно: если они установлены, их можно подключить, но основной прогон сделан без сетевой установки зависимостей.
"""
    ),
    code(
        """
from pathlib import Path
from importlib.util import find_spec
import json
import math
import time

import numpy as np
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/MVRonkin/TimeSeriesCourse/main/OLD%20Versions/2026/datasets/Electricity%20Consumption%20and%20Production%20Data/Electricity.csv"
RAW_PATH = Path("Electricity.csv")
DATA_DIR = Path("data")
ARTIFACTS_DIR = Path("artifacts")
DATA_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)

PREPARED_PATH = DATA_DIR / "electricity_daily_prepared.csv"
FORECAST_HORIZON = 7
RANDOM_STATE = 42

OPTIONAL_FRAMEWORKS = {
    "statsforecast": find_spec("statsforecast") is not None,
    "mlforecast": find_spec("mlforecast") is not None,
    "neuralforecast": find_spec("neuralforecast") is not None,
    "prophet": find_spec("prophet") is not None,
}
print("Доступность дополнительных фреймворков:", OPTIONAL_FRAMEWORKS)
"""
    ),
    md(
        """
## 1. Загрузка и подготовка данных

Загружаем локальный CSV, приводим временную метку к `datetime`, проверяем регулярность и строим дневной ряд.
"""
    ),
    code(
        """
def load_electricity_data(local_path=RAW_PATH, url=DATA_URL):
    \"\"\"Загружает датасет из локального файла; URL оставлен для воспроизводимости источника.\"\"\"
    if local_path.exists():
        return pd.read_csv(local_path)
    return pd.read_csv(url)


def prepare_daily_series(raw_df):
    \"\"\"Очищает почасовой ряд и агрегирует его до дневного среднего потребления.\"\"\"
    df = raw_df.copy()
    df["DateTime"] = pd.to_datetime(df["DateTime"])
    numeric_cols = [col for col in df.columns if col != "DateTime"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df = df.sort_values("DateTime").drop_duplicates("DateTime")

    hourly = df.set_index("DateTime").asfreq("h")
    hourly[numeric_cols] = hourly[numeric_cols].interpolate(limit_direction="both")
    daily = hourly.resample("D").mean().reset_index()
    daily = daily.rename(columns={"DateTime": "ds", "Consumption": "y"})
    daily["unique_id"] = "electricity_consumption"
    ordered_cols = ["unique_id", "ds", "y"] + [c for c in daily.columns if c not in ["unique_id", "ds", "y"]]
    daily = daily[ordered_cols]
    return hourly.reset_index(), daily


raw_df = load_electricity_data()
hourly_df, daily_df = prepare_daily_series(raw_df)
daily_df.to_csv(PREPARED_PATH, index=False)

print("Сырой датасет:", raw_df.shape)
print("Дневной ряд:", daily_df.shape)
print("Период:", daily_df["ds"].min().date(), "-", daily_df["ds"].max().date())
display(raw_df.head())
display(daily_df.head())
"""
    ),
    md(
        """
## 2. Базовое качество данных и постановка задачи

Проверяем пропуски, типы данных, дубликаты и фиксируем параметры прикладной задачи.
"""
    ),
    code(
        """
def dataframe_quality_report(df, time_col):
    \"\"\"Формирует отчет о типах, пропусках и дубликатах временных меток.\"\"\"
    report = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_share": df.isna().mean().round(4),
    })
    duplicates = int(df.duplicated(time_col).sum())
    return report, duplicates


quality_report, duplicate_dates = dataframe_quality_report(raw_df, "DateTime")
task_statement = pd.DataFrame({
    "Параметр": ["Тип", "Цель", "Горизонт", "Режим", "Глобальная модель", "Метрики"],
    "Выбор": [
        "одномерный прогноз временного ряда",
        "среднесуточное потребление электроэнергии",
        f"{FORECAST_HORIZON} дней",
        "офлайн с периодическим переобучением",
        "не нужна, выбран один ряд",
        "MAE, RMSE, MAPE",
    ],
})

display(quality_report)
print("Дубликаты DateTime:", duplicate_dates)
display(task_statement)
"""
    ),
    md(
        """
## 3. EDA: тренд, сезонность и распределения

Без графических библиотек выводим числовые EDA-таблицы: месячные, недельные и годовые статистики, а также скользящие средние.
"""
    ),
    code(
        """
daily_eda = daily_df.copy()
daily_eda["year"] = daily_eda["ds"].dt.year
daily_eda["month"] = daily_eda["ds"].dt.month
daily_eda["dayofweek"] = daily_eda["ds"].dt.dayofweek
daily_eda["rolling_7"] = daily_eda["y"].rolling(7).mean()
daily_eda["rolling_30"] = daily_eda["y"].rolling(30).mean()

monthly_stats = daily_eda.groupby("month")["y"].agg(["count", "mean", "std", "min", "max"]).round(2)
weekly_stats = daily_eda.groupby("dayofweek")["y"].agg(["count", "mean", "std", "min", "max"]).round(2)
yearly_stats = daily_eda.groupby("year")["y"].agg(["count", "mean", "std", "min", "max"]).round(2)

print("Описание целевого ряда:")
display(daily_eda["y"].describe().round(2).to_frame())
print("Месячная сезонность:")
display(monthly_stats)
print("Недельная сезонность:")
display(weekly_stats)
print("Годы:")
display(yearly_stats)
"""
    ),
    md(
        """
## 4. Автокорреляция и стационарность

Оцениваем автокорреляцию на ключевых лагах и сравниваем дисперсию исходного ряда с сезонной разностью.
"""
    ),
    code(
        """
def autocorrelation(series, lag):
    \"\"\"Считает автокорреляцию ряда для заданного лага.\"\"\"
    return float(series.autocorr(lag=lag))


def stationarity_proxy(series):
    \"\"\"Возвращает простую числовую оценку изменчивости для сравнения преобразований ряда.\"\"\"
    clean = pd.Series(series).dropna()
    return {
        "mean": float(clean.mean()),
        "std": float(clean.std()),
        "diff_std": float(clean.diff().dropna().std()),
        "coefficient_of_variation": float(clean.std() / clean.mean()),
    }


acf_table = pd.DataFrame({
    "lag": [1, 2, 3, 7, 14, 28, 365],
    "autocorrelation": [autocorrelation(daily_df["y"], lag) for lag in [1, 2, 3, 7, 14, 28, 365]],
}).round(4)

stationarity_table = pd.DataFrame([
    {"series": "original", **stationarity_proxy(daily_df["y"])},
    {"series": "seasonal_diff_7", **stationarity_proxy(daily_df["y"].diff(7))},
]).round(4)

display(acf_table)
display(stationarity_table)
"""
    ),
    md(
        """
## 5. Метрики и разбиение на train/test

Создаем общие функции MAE, RMSE и MAPE, чтобы сравнивать все модели одинаково.
"""
    ),
    code(
        """
def forecast_metrics(actual, predicted, model_name, group):
    \"\"\"Считает MAE, RMSE и MAPE для прогноза одной модели.\"\"\"
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mae = np.mean(np.abs(actual - predicted))
    rmse = math.sqrt(np.mean((actual - predicted) ** 2))
    mape = np.mean(np.abs((actual - predicted) / actual))
    return {"group": group, "model": model_name, "MAE": mae, "RMSE": rmse, "MAPE": mape}


def train_test_split_ts(df, horizon=FORECAST_HORIZON):
    \"\"\"Делит ряд на train и test без перемешивания.\"\"\"
    return df.iloc[:-horizon].copy(), df.iloc[-horizon:].copy()


train_df, test_df = train_test_split_ts(daily_df)
print("Train:", train_df["ds"].min().date(), "-", train_df["ds"].max().date(), len(train_df))
print("Test:", test_df["ds"].min().date(), "-", test_df["ds"].max().date(), len(test_df))
"""
    ),
    md(
        """
## 6. Статистические методы прогнозирования

Сравниваем не менее 5 статистических методов: Naive, Seasonal Naive, Drift, Moving Average, Simple Exponential Smoothing, Theta-like и ручной Seasonal AR.
"""
    ),
    code(
        """
def naive_forecast(train, horizon):
    \"\"\"Повторяет последнее наблюдение на весь горизонт.\"\"\"
    return np.repeat(train["y"].iloc[-1], horizon)


def seasonal_naive_forecast(train, horizon, season_length=7):
    \"\"\"Повторяет значения последнего полного сезона.\"\"\"
    pattern = train["y"].iloc[-season_length:].to_numpy()
    return np.resize(pattern, horizon)


def drift_forecast(train, horizon):
    \"\"\"Строит линейный прогноз от первого к последнему наблюдению.\"\"\"
    y = train["y"].to_numpy()
    slope = (y[-1] - y[0]) / max(len(y) - 1, 1)
    return np.array([y[-1] + slope * step for step in range(1, horizon + 1)])


def moving_average_forecast(train, horizon, window=14):
    \"\"\"Использует среднее последних window дней как прогноз.\"\"\"
    return np.repeat(train["y"].tail(window).mean(), horizon)


def exp_smoothing_forecast(train, horizon, alpha=0.3):
    \"\"\"Реализует простое экспоненциальное сглаживание.\"\"\"
    level = float(train["y"].iloc[0])
    for value in train["y"].iloc[1:]:
        level = alpha * value + (1 - alpha) * level
    return np.repeat(level, horizon)


def theta_like_forecast(train, horizon, season_length=7):
    \"\"\"Комбинирует drift и seasonal naive как легкую Theta-подобную модель.\"\"\"
    return 0.5 * drift_forecast(train, horizon) + 0.5 * seasonal_naive_forecast(train, horizon, season_length)


def seasonal_ar_forecast(train, horizon, lags=(1, 7, 14)):
    \"\"\"Строит ручную авторегрессию по лагам через least squares.\"\"\"
    y = train["y"].to_numpy(dtype=float)
    max_lag = max(lags)
    rows, target = [], []
    for i in range(max_lag, len(y)):
        rows.append([1.0] + [y[i - lag] for lag in lags])
        target.append(y[i])
    coef = np.linalg.lstsq(np.asarray(rows), np.asarray(target), rcond=None)[0]
    history = list(y)
    preds = []
    for _ in range(horizon):
        row = np.array([1.0] + [history[-lag] for lag in lags])
        pred = float(row @ coef)
        preds.append(pred)
        history.append(pred)
    return np.asarray(preds)


stat_models = {
    "Naive": naive_forecast(train_df, FORECAST_HORIZON),
    "SeasonalNaive_7": seasonal_naive_forecast(train_df, FORECAST_HORIZON, 7),
    "Drift": drift_forecast(train_df, FORECAST_HORIZON),
    "MovingAverage_14": moving_average_forecast(train_df, FORECAST_HORIZON, 14),
    "SimpleExpSmoothing_alpha_0_3": exp_smoothing_forecast(train_df, FORECAST_HORIZON, 0.3),
    "ThetaLike": theta_like_forecast(train_df, FORECAST_HORIZON, 7),
    "ManualSeasonalAR_lags_1_7_14": seasonal_ar_forecast(train_df, FORECAST_HORIZON),
}

stat_results = []
stat_forecasts = test_df[["ds", "y"]].copy()
for name, pred in stat_models.items():
    stat_forecasts[name] = pred
    stat_results.append(forecast_metrics(test_df["y"], pred, name, "Statistical"))
stat_results_df = pd.DataFrame(stat_results).sort_values("MAE").reset_index(drop=True)
display(stat_results_df.round(4))
"""
    ),
    md(
        """
## 7. Feature engineering для ML

Создаем календарные, лаговые и rolling-признаки. Это соответствует подходу `mlforecast`: признаки зависят только от прошлых значений ряда.
"""
    ),
    code(
        """
def make_features(df):
    \"\"\"Создает признаки для supervised-прогноза временного ряда.\"\"\"
    features = df[["ds", "y"]].copy()
    features["dayofweek"] = features["ds"].dt.dayofweek
    features["month"] = features["ds"].dt.month
    features["dayofyear"] = features["ds"].dt.dayofyear
    features["is_weekend"] = features["dayofweek"].isin([5, 6]).astype(int)
    for lag in [1, 2, 3, 7, 14, 28]:
        features[f"lag_{lag}"] = features["y"].shift(lag)
    shifted = features["y"].shift(1)
    for window in [7, 14, 28]:
        features[f"roll_mean_{window}"] = shifted.rolling(window).mean()
        features[f"roll_std_{window}"] = shifted.rolling(window).std()
    return features.dropna().reset_index(drop=True)


feature_df = make_features(train_df)
feature_columns = [c for c in feature_df.columns if c not in ["ds", "y"]]
print("Количество признаков:", len(feature_columns))
display(feature_df.head())
"""
    ),
    md(
        """
## 8. ML-модели

Сравниваем 3 data-driven ML-метода: Linear Regression, Ridge Regression и KNN Regression. Все обучаются на одинаковой матрице признаков.
"""
    ),
    code(
        """
def standardize_fit(X):
    \"\"\"Считает среднее и стандартное отклонение для стандартизации признаков.\"\"\"
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


def standardize_transform(X, mean, std):
    \"\"\"Применяет стандартизацию с заранее посчитанными параметрами.\"\"\"
    return (X - mean) / std


def fit_linear_regression(X, y, alpha=0.0):
    \"\"\"Обучает линейную или ridge-регрессию через нормальное уравнение.\"\"\"
    X_design = np.column_stack([np.ones(len(X)), X])
    penalty = np.eye(X_design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.solve(X_design.T @ X_design + penalty, X_design.T @ y)


def predict_linear_regression(X, coef):
    \"\"\"Возвращает прогноз линейной модели для матрицы признаков.\"\"\"
    return np.column_stack([np.ones(len(X)), X]) @ coef


def predict_knn(X_train, y_train, X_new, k=15):
    \"\"\"Прогнозирует средним значением k ближайших соседей.\"\"\"
    preds = []
    for row in X_new:
        distances = np.sqrt(((X_train - row) ** 2).sum(axis=1))
        nearest = np.argsort(distances)[:k]
        preds.append(float(np.mean(y_train[nearest])))
    return np.asarray(preds)


def recursive_feature_forecast(predict_one, history_df, horizon):
    \"\"\"Выполняет рекурсивный прогноз, добавляя каждый прогноз в историю.\"\"\"
    history = history_df[["ds", "y"]].copy()
    preds = []
    for _ in range(horizon):
        next_date = history["ds"].max() + pd.Timedelta(days=1)
        candidate = pd.concat([history, pd.DataFrame({"ds": [next_date], "y": [history["y"].iloc[-1]]})], ignore_index=True)
        features = make_features(candidate).tail(1)
        yhat = float(predict_one(features[feature_columns].to_numpy(dtype=float))[0])
        preds.append(yhat)
        history = pd.concat([history, pd.DataFrame({"ds": [next_date], "y": [yhat]})], ignore_index=True)
    return np.asarray(preds)


X_train_raw = feature_df[feature_columns].to_numpy(dtype=float)
y_train = feature_df["y"].to_numpy(dtype=float)
X_mean, X_std = standardize_fit(X_train_raw)
X_train_scaled = standardize_transform(X_train_raw, X_mean, X_std)

linear_coef = fit_linear_regression(X_train_scaled, y_train, alpha=0.0)
ridge_coef = fit_linear_regression(X_train_scaled, y_train, alpha=25.0)

ml_predictors = {
    "ML_LinearRegression": lambda X: predict_linear_regression(standardize_transform(X, X_mean, X_std), linear_coef),
    "ML_Ridge_alpha_25": lambda X: predict_linear_regression(standardize_transform(X, X_mean, X_std), ridge_coef),
    "ML_KNN_k_15": lambda X: predict_knn(X_train_scaled, y_train, standardize_transform(X, X_mean, X_std), k=15),
}

ml_results = []
ml_forecasts = test_df[["ds", "y"]].copy()
for name, predictor in ml_predictors.items():
    pred = recursive_feature_forecast(predictor, train_df, FORECAST_HORIZON)
    ml_forecasts[name] = pred
    ml_results.append(forecast_metrics(test_df["y"], pred, name, "ML"))

ml_results_df = pd.DataFrame(ml_results).sort_values("MAE").reset_index(drop=True)
display(ml_results_df.round(4))
"""
    ),
    md(
        """
## 9. DL-модели

Сравниваем 3 нейросетевых варианта на `numpy`: MLP-small, MLP-medium, MLP-deep. Если `neuralforecast` установлен, в реальном проекте здесь можно заменить блок на NBEATS/NHITS/LSTM.
"""
    ),
    code(
        """
def train_mlp(X, y, hidden_size=16, epochs=350, lr=0.01, seed=RANDOM_STATE):
    \"\"\"Обучает простую односкрытую MLP-сеть с tanh-активацией и MSE-loss.\"\"\"
    rng = np.random.default_rng(seed)
    y_mean, y_std = y.mean(), y.std()
    y_scaled = (y - y_mean) / y_std
    W1 = rng.normal(0, 0.1, size=(X.shape[1], hidden_size))
    b1 = np.zeros(hidden_size)
    W2 = rng.normal(0, 0.1, size=(hidden_size, 1))
    b2 = np.zeros(1)
    n = len(X)
    for _ in range(epochs):
        H = np.tanh(X @ W1 + b1)
        yhat = (H @ W2 + b2).ravel()
        error = yhat - y_scaled
        d_yhat = 2 * error[:, None] / n
        dW2 = H.T @ d_yhat
        db2 = d_yhat.sum(axis=0)
        dH = d_yhat @ W2.T
        dZ = dH * (1 - H ** 2)
        dW1 = X.T @ dZ
        db1 = dZ.sum(axis=0)
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "y_mean": y_mean, "y_std": y_std}


def predict_mlp(X, params):
    \"\"\"Возвращает прогноз обученной MLP-сети в исходной шкале целевой переменной.\"\"\"
    H = np.tanh(X @ params["W1"] + params["b1"])
    y_scaled = (H @ params["W2"] + params["b2"]).ravel()
    return y_scaled * params["y_std"] + params["y_mean"]


dl_configs = {
    "DL_MLP_small_8": {"hidden_size": 8, "epochs": 300, "lr": 0.01, "seed": 1},
    "DL_MLP_medium_16": {"hidden_size": 16, "epochs": 400, "lr": 0.008, "seed": 2},
    "DL_MLP_deep_proxy_32": {"hidden_size": 32, "epochs": 450, "lr": 0.006, "seed": 3},
}

dl_results = []
dl_forecasts = test_df[["ds", "y"]].copy()
for name, params in dl_configs.items():
    mlp = train_mlp(X_train_scaled, y_train, **params)
    predictor = lambda X, mlp=mlp: predict_mlp(standardize_transform(X, X_mean, X_std), mlp)
    pred = recursive_feature_forecast(predictor, train_df, FORECAST_HORIZON)
    dl_forecasts[name] = pred
    dl_results.append(forecast_metrics(test_df["y"], pred, name, "DL"))

dl_results_df = pd.DataFrame(dl_results).sort_values("MAE").reset_index(drop=True)
display(dl_results_df.round(4))
"""
    ),
    md(
        """
## 10. Аномалии временного ряда

Сравниваем 3 метода: rolling z-score, IQR по сезонным остаткам и distance-based detector по признакам.
"""
    ),
    code(
        """
def rolling_zscore_anomalies(series, window=30, threshold=3.0):
    \"\"\"Находит аномалии по модулю rolling z-score.\"\"\"
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    score = (series - mean) / std
    return score.abs() > threshold, score


def seasonal_iqr_anomalies(df, period=7, multiplier=1.5):
    \"\"\"Удаляет недельный профиль и ищет выбросы в остатках через IQR.\"\"\"
    temp = df.copy()
    temp["dow"] = temp["ds"].dt.dayofweek
    seasonal_profile = temp.groupby("dow")["y"].transform("median")
    trend = temp["y"].rolling(30, center=True, min_periods=7).median().bfill().ffill()
    resid = temp["y"] - seasonal_profile - (trend - trend.median())
    q1, q3 = resid.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (resid < q1 - multiplier * iqr) | (resid > q3 + multiplier * iqr), resid


def feature_distance_anomalies(df, contamination=0.02):
    \"\"\"Ищет аномалии по расстоянию в пространстве лаговых и календарных признаков.\"\"\"
    features = make_features(df)
    X = features[feature_columns].to_numpy(dtype=float)
    mean, std = standardize_fit(X)
    Z = standardize_transform(X, mean, std)
    distance = np.sqrt((Z ** 2).sum(axis=1))
    threshold = np.quantile(distance, 1 - contamination)
    flags = pd.Series(False, index=df.index)
    flags.iloc[features.index + 28] = distance > threshold
    return flags, pd.Series(distance)


z_flags, z_score = rolling_zscore_anomalies(daily_df["y"])
seasonal_flags, seasonal_resid = seasonal_iqr_anomalies(daily_df)
distance_flags, distance_score = feature_distance_anomalies(daily_df)

anomaly_summary = pd.DataFrame({
    "method": ["Rolling z-score", "Seasonal residual IQR", "Feature distance detector"],
    "parameters": ["window=30, threshold=3", "period=7, multiplier=1.5", "contamination=0.02"],
    "n_anomalies": [int(z_flags.sum()), int(seasonal_flags.sum()), int(distance_flags.sum())],
})
display(anomaly_summary)
display(daily_df.loc[seasonal_flags.values, ["ds", "y"]].head(10))
"""
    ),
    md(
        """
## 11. Сводная таблица методов

Объединяем бейзлайн, статистические, ML и DL модели. Победитель выбирается по MAE.
"""
    ),
    code(
        """
baseline_result = pd.DataFrame([
    forecast_metrics(test_df["y"], naive_forecast(train_df, FORECAST_HORIZON), "Baseline_LastValue", "Baseline")
])
all_results = pd.concat([baseline_result, stat_results_df, ml_results_df, dl_results_df], ignore_index=True)
all_results = all_results.sort_values("MAE").reset_index(drop=True)
all_results["MAPE_percent"] = all_results["MAPE"] * 100
best_overall = all_results.iloc[0].to_dict()

display(all_results[["group", "model", "MAE", "RMSE", "MAPE_percent"]].round(4))
print("Лучшая модель:", best_overall["model"], "MAE=", round(best_overall["MAE"], 3))
"""
    ),
    md(
        """
## 12. Пайплайн прогнозирования

Оформляем итоговый workflow в функцию: загрузка, подготовка, обучение выбранной модели, прогноз, метрики и сохранение артефактов.
"""
    ),
    code(
        """
def run_forecasting_pipeline(raw_path=RAW_PATH, horizon=FORECAST_HORIZON):
    \"\"\"Запускает полный пайплайн прогноза временного ряда и возвращает прогноз с метриками.\"\"\"
    raw = load_electricity_data(raw_path)
    _, daily = prepare_daily_series(raw)
    train, test = train_test_split_ts(daily, horizon)
    features = make_features(train)
    X_raw = features[feature_columns].to_numpy(dtype=float)
    y = features["y"].to_numpy(dtype=float)
    mean, std = standardize_fit(X_raw)
    X = standardize_transform(X_raw, mean, std)

    start_fit = time.perf_counter()
    coef = fit_linear_regression(X, y, alpha=25.0)
    fit_seconds = time.perf_counter() - start_fit

    def predictor(X_new):
        return predict_linear_regression(standardize_transform(X_new, mean, std), coef)

    start_predict = time.perf_counter()
    pred = recursive_feature_forecast(predictor, train, horizon)
    predict_seconds = time.perf_counter() - start_predict

    forecast = test[["ds", "y"]].copy()
    forecast["yhat"] = pred
    metrics = forecast_metrics(test["y"], pred, "Pipeline_Ridge_alpha_25", "Pipeline")
    metrics.update({"fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
    return forecast, pd.DataFrame([metrics]), daily


pipeline_forecast, pipeline_metrics, pipeline_daily = run_forecasting_pipeline()
pipeline_forecast.to_csv(ARTIFACTS_DIR / "pipeline_forecast.csv", index=False)
pipeline_metrics.to_csv(ARTIFACTS_DIR / "pipeline_metrics.csv", index=False)
display(pipeline_forecast.round(3))
display(pipeline_metrics.round(4))
"""
    ),
    md(
        """
## 13. Backtesting и производительность

Проводим rolling backtesting и несколько запусков пайплайна для оценки устойчивости и скорости.
"""
    ),
    code(
        """
def rolling_backtest(df, initial_size=900, horizon=7, step=60):
    \"\"\"Выполняет rolling backtesting для ridge-пайплайна.\"\"\"
    rows = []
    for train_end in range(initial_size, len(df) - horizon + 1, step):
        train = df.iloc[:train_end].copy()
        test = df.iloc[train_end:train_end + horizon].copy()
        features = make_features(train)
        X_raw = features[feature_columns].to_numpy(dtype=float)
        y = features["y"].to_numpy(dtype=float)
        mean, std = standardize_fit(X_raw)
        X = standardize_transform(X_raw, mean, std)
        coef = fit_linear_regression(X, y, alpha=25.0)
        predictor = lambda X_new, mean=mean, std=std, coef=coef: predict_linear_regression(standardize_transform(X_new, mean, std), coef)
        pred = recursive_feature_forecast(predictor, train, horizon)
        metric = forecast_metrics(test["y"], pred, "Backtest_Ridge", "Backtest")
        metric["window_start"] = test["ds"].min()
        metric["window_end"] = test["ds"].max()
        rows.append(metric)
    return pd.DataFrame(rows)


backtest_results = rolling_backtest(daily_df)
timing_rows = []
for run in range(3):
    _, metrics, _ = run_forecasting_pipeline()
    metrics["run"] = run + 1
    timing_rows.append(metrics)
timing_df = pd.concat(timing_rows, ignore_index=True)

backtest_results.to_csv(ARTIFACTS_DIR / "rolling_backtest_results.csv", index=False)
timing_df.to_csv(ARTIFACTS_DIR / "timing_results.csv", index=False)
display(backtest_results[["MAE", "RMSE", "MAPE"]].describe().round(4))
display(timing_df[["run", "fit_seconds", "predict_seconds", "MAE", "RMSE", "MAPE"]].round(4))
"""
    ),
    md(
        """
## 14. Генерация Markdown-отчета

Сохраняем фактические результаты эксперимента в `REPORT.md`.
"""
    ),
    code(
        """
def markdown_table(df, digits=3):
    \"\"\"Преобразует DataFrame в markdown-таблицу без внешних зависимостей.\"\"\"
    table = df.copy()
    for col in table.select_dtypes(include=[np.number]).columns:
        table[col] = table[col].map(lambda x: f"{x:.{digits}f}")
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in cols) + " |")
    return "\\n".join(lines)


report = f'''# Отчет об исследовании временного ряда

## Описание ВР

Использован датасет `Electricity Consumption and Production Data` из репозитория курса: {DATA_URL}

Локальный файл: `Electricity.csv`. В исходных данных {raw_df.shape[0]} почасовых наблюдений и {raw_df.shape[1]} колонок. Целевая переменная `Consumption` агрегирована до дневного среднего значения `y`.

Период подготовленного ряда: {daily_df["ds"].min().date()} - {daily_df["ds"].max().date()}. Количество дневных наблюдений: {len(daily_df)}.

## Постановка задачи

Цель: офлайн-прогноз среднесуточного потребления электроэнергии на {FORECAST_HORIZON} дней вперед. Глобальная модель не требуется, потому что прогнозируется один ряд. Метрики: MAE, RMSE, MAPE. Тестовая выборка: последние {FORECAST_HORIZON} дней, дополнительно выполнен rolling backtesting.

## EDA ВР

Проверены типы данных, пропуски, дубликаты временных меток, месячная и недельная сезонность, годовые статистики, автокорреляция и сезонное дифференцирование. Высокая автокорреляция на лагах 1 и 7 подтверждает необходимость лагов и недельной сезонности.

Автокорреляция:

{markdown_table(acf_table)}

Месячная сезонность:

{markdown_table(monthly_stats.reset_index())}

## Анализ аномалий

Сравнивались 3 метода: rolling z-score, seasonal residual IQR и feature distance detector. Основным выбран `Seasonal residual IQR`, потому что он сначала удаляет недельный профиль и локальный тренд, а затем ищет выбросы в остатках.

{markdown_table(anomaly_summary)}

## Таблица выбора методов анализа ВР

{markdown_table(all_results[["group", "model", "MAE", "RMSE", "MAPE_percent"]])}

Лучший метод на тестовом окне: **{best_overall["model"]}** с MAE={best_overall["MAE"]:.3f}. Параметры статистических моделей выбраны по EDA: недельный сезон `7`, ручная авторегрессия использует лаги `1, 7, 14`. ML и DL используют календарные признаки, лаги `1, 2, 3, 7, 14, 28` и rolling-окна `7, 14, 28`.

## Пайплайн решения задачи

Пайплайн `run_forecasting_pipeline` выполняет загрузку данных, подготовку дневного ряда, feature engineering, обучение ridge-регрессии, рекурсивный прогноз на {FORECAST_HORIZON} дней, расчет MAE/RMSE/MAPE и сохранение артефактов.

Метрики пайплайна:

{markdown_table(pipeline_metrics)}

## Тестирование пайплайна

Выполнены rolling backtesting и тест производительности на 3 запусках.

Backtesting:

{markdown_table(backtest_results[["MAE", "RMSE", "MAPE"]].describe().reset_index())}

Производительность:

{markdown_table(timing_df[["run", "fit_seconds", "predict_seconds", "MAE", "RMSE", "MAPE"]])}

## Чек-лист выполнения

- Подготовленный датасет сохранен в `data/electricity_daily_prepared.csv`.
- Код пайплайна находится в `final_timeseries_project.ipynb`.
- Сравнены baseline, 7 статистических методов, 3 ML-метода и 3 DL-метода.
- Сравнены 3 метода выявления аномалий.
- Результаты пайплайна сохранены в `artifacts/`.
- Отчет сохранен в `REPORT.md`.
'''

Path("REPORT.md").write_text(report, encoding="utf-8")
print("REPORT.md обновлен фактическими результатами.")
"""
    ),
    md(
        """
## 15. Финальная проверка требований

Проверяем, что артефакты созданы, а количество методов соответствует заданию.
"""
    ),
    code(
        """
checklist = pd.DataFrame({
    "requirement": [
        "prepared_dataset_exists",
        "pipeline_forecast_exists",
        "pipeline_metrics_exists",
        "backtest_results_exists",
        "report_exists",
        "at_least_5_stat_methods",
        "at_least_3_ml_methods",
        "at_least_3_dl_methods",
        "at_least_3_anomaly_methods",
    ],
    "passed": [
        PREPARED_PATH.exists(),
        (ARTIFACTS_DIR / "pipeline_forecast.csv").exists(),
        (ARTIFACTS_DIR / "pipeline_metrics.csv").exists(),
        (ARTIFACTS_DIR / "rolling_backtest_results.csv").exists(),
        Path("REPORT.md").exists(),
        len(stat_results_df) >= 5,
        len(ml_results_df) >= 3,
        len(dl_results_df) >= 3,
        len(anomaly_summary) >= 3,
    ],
})
display(checklist)
assert checklist["passed"].all(), "Не все требования выполнены"
print("Все проверяемые требования выполнены.")
"""
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

Path("final_timeseries_project.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
print("final_timeseries_project.ipynb created")
