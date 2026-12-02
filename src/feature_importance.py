import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
FIGURES_DIR = BASE_DIR / "results" / "figures"
TABLES_DIR = BASE_DIR / "results" / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# Загружаем данные
sales = pd.read_csv(DATA_DIR / "sales data-set.csv")
features = pd.read_csv(DATA_DIR / "Features data set.csv")
stores = pd.read_csv(DATA_DIR / "stores data-set.csv")

sales["Date"] = pd.to_datetime(sales["Date"], dayfirst=True)
features["Date"] = pd.to_datetime(features["Date"], dayfirst=True)

features["Year"] = features["Date"].dt.year

# Объединяем таблицы
data = sales.merge(
    features,
    on=["Store", "Date", "IsHoliday"],
    how="left"
)

data = data.merge(
    stores,
    on="Store",
    how="left"
)

# Подготовка признаков
data["Month"] = data["Date"].dt.month
data["Week"] = data["Date"].dt.isocalendar().week.astype(int)
data["Day"] = data["Date"].dt.day

markdown_columns = [
    "MarkDown1", "MarkDown2", "MarkDown3",
    "MarkDown4", "MarkDown5"
]

data[markdown_columns] = data[markdown_columns].fillna(0)

data = pd.get_dummies(data, columns=["Type"], dtype=int)

# Делим данные по датам
unique_dates = sorted(data["Date"].unique())
split_index = int(len(unique_dates) * 0.8)
split_date = unique_dates[split_index]

train_data = data[data["Date"] < split_date]

X_train = train_data.drop(columns=["Weekly_Sales", "Date"])
y_train = train_data["Weekly_Sales"]

X_train["IsHoliday"] = X_train["IsHoliday"].astype(int)

# Обучаем Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest for feature importance...")
model.fit(X_train, y_train)

# Получаем важность признаков
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:")
print(importance.to_string(index=False))

# Сохраняем таблицу
importance.to_csv(
    TABLES_DIR / "feature_importance.csv",
    index=False
)

# Строим график
top_features = importance.head(10).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 10 Feature Importance - Random Forest")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "feature_importance.png",
    dpi=300
)

plt.close()

print("\nFeature importance saved successfully!")