
import pandas as pd
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

# ==========================================
# LOAD PREPARED DATA
# ==========================================

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

sales = pd.read_csv(DATA_DIR / "sales data-set.csv")
features = pd.read_csv(DATA_DIR / "Features data set.csv")
stores = pd.read_csv(DATA_DIR / "stores data-set.csv")

sales["Date"] = pd.to_datetime(
    sales["Date"], dayfirst=True
)
features["Date"] = pd.to_datetime(
    features["Date"], dayfirst=True
)

features["Year"] = features["Date"].dt.year

merged_data = pd.merge(
    sales,
    features,
    on=["Store", "Date"],
    how="left",
    suffixes=("", "_feature"),
    validate="many_to_one"
)

merged_data = pd.merge(
    merged_data,
    stores,
    on="Store",
    how="left",
    validate="many_to_one"
)

# ==========================================
# DATA PREPROCESSING
# ==========================================

merged_data = merged_data.drop(
    columns=["IsHoliday_feature"]
)

merged_data["Month"] = merged_data["Date"].dt.month
merged_data["Week"] = (
    merged_data["Date"].dt.isocalendar().week.astype(int)
)
merged_data["Day"] = merged_data["Date"].dt.day

markdown_columns = [
    "MarkDown1",
    "MarkDown2",
    "MarkDown3",
    "MarkDown4",
    "MarkDown5"
]

merged_data[markdown_columns] = (
    merged_data[markdown_columns].fillna(0)
)

merged_data = pd.get_dummies(
    merged_data,
    columns=["Type"],
    dtype=int
)

merged_data = merged_data.sort_values(
    by="Date"
).reset_index(drop=True)

# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

unique_dates = sorted(merged_data["Date"].unique())

split_date_index = int(len(unique_dates) * 0.8)
split_date = unique_dates[split_date_index]

train_data = merged_data[
    merged_data["Date"] < split_date
]

test_data = merged_data[
    merged_data["Date"] >= split_date
]

X_train = train_data.drop(
    columns=["Weekly_Sales", "Date"]
)
y_train = train_data["Weekly_Sales"]

X_test = test_data.drop(
    columns=["Weekly_Sales", "Date"]
)
y_test = test_data["Weekly_Sales"]

print("\n========== DATA LEAKAGE CHECK ==========")

# 1. Проверяем, что целевая переменная отсутствует среди признаков
target_column = "Weekly_Sales"

print("\n1. Target leakage:")
if target_column not in X_train.columns:
    print("OK: Weekly_Sales is not in X_train")
else:
    print("WARNING: Weekly_Sales found in X_train!")

# 2. Проверяем совпадение признаков обучения и тестирования
print("\n2. Feature consistency:")
if list(X_train.columns) == list(X_test.columns):
    print("OK: Train and test features are identical")
else:
    print("WARNING: Train and test features differ!")

# 3. Проверяем разделение дат
print("\n3. Date separation:")
print("Train last date:", train_data["Date"].max())
print("Test first date:", test_data["Date"].min())

if train_data["Date"].max() < test_data["Date"].min():
    print("OK: No date overlap between train and test")
else:
    print("WARNING: Possible temporal leakage!")

# 4. Проверяем пропущенные значения
print("\n4. Missing values:")
print("Train missing values:", X_train.isnull().sum().sum())
print("Test missing values:", X_test.isnull().sum().sum())

print("\n========== CHECK COMPLETED ==========")

# Преобразуем IsHoliday из bool в int
X_train["IsHoliday"] = X_train["IsHoliday"].astype(int)
X_test["IsHoliday"] = X_test["IsHoliday"].astype(int)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Split date:", split_date)

# ==========================================
# MODEL TRAINING
# ==========================================

print("\nTraining Linear Regression...")

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

print("Linear Regression completed!")

print("\nTraining Random Forest...")

random_forest_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(X_train, y_train)

print("Random Forest completed!")

print("\nTraining Gradient Boosting...")

gradient_boosting_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

gradient_boosting_model.fit(X_train, y_train)

print("Gradient Boosting completed!")

print("\nAll models trained successfully!")



# ==========================================
# MODEL EVALUATION
# ==========================================

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np

models = {
    "Linear Regression": linear_model,
    "Random Forest": random_forest_model,
    "Gradient Boosting": gradient_boosting_model
}

results = []

print("\nMODEL EVALUATION")

for name, model in models.items():

    # Получаем прогнозы
    predictions = model.predict(X_test)

    # Рассчитываем метрики
    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{name}")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")

# Создаем итоговую таблицу
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE"
)
# 2
print("\nFINAL COMPARISON")
print(results_df.to_string(index=False))

# Сохраняем результаты
RESULTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "tables"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

print("\nResults saved to results/tables/model_comparison.csv")


import matplotlib.pyplot as plt

# Получаем прогнозы Random Forest
rf_predictions = random_forest_model.predict(X_test)

# Рассчитываем ошибки
residuals = y_test - rf_predictions

# Сохраняем реальные и предсказанные значения
predictions_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": rf_predictions,
    "Error": residuals
})

predictions_df.to_csv(
    RESULTS_DIR / "random_forest_predictions.csv",
    index=False
)

# График: реальные и предсказанные продажи
sample = predictions_df.sample(
    n=min(3000, len(predictions_df)),
    random_state=42
)

plt.figure(figsize=(8, 6))
plt.scatter(sample["Actual"], sample["Predicted"], alpha=0.3)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Random Forest: Actual vs Predicted")
plt.tight_layout()
plt.savefig(
    RESULTS_DIR.parent / "figures" / "actual_vs_predicted.png",
    dpi=300
)
plt.close()

# График распределения ошибок
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50)
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Random Forest: Residual Distribution")
plt.tight_layout()
plt.savefig(
    RESULTS_DIR.parent / "figures" / "residual_distribution.png",
    dpi=300
)
plt.close()

print("\nAdditional evaluation completed!")
print("Predictions and diagnostic charts saved.")