
import pandas as pd
from pathlib import Path

# Путь к папке с исходными данными
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Загружаем три CSV-файла
sales = pd.read_csv(DATA_DIR / "sales data-set.csv")
features = pd.read_csv(DATA_DIR / "Features data set.csv")
stores = pd.read_csv(DATA_DIR / "stores data-set.csv")

# Выводим информацию о таблицах
print("SALES DATA")
print(sales.shape)
print(sales.head())

print("\nFEATURES DATA")
print(features.shape)
print(features.head())

print("\nSTORES DATA")
print(stores.shape)
print(stores.head())



# Проверка качества исходных данных

datasets = {
    "Sales": sales,
    "Features": features,
    "Stores": stores
}

for name, df in datasets.items():
    print(f"\n{'=' * 50}")
    print(f"DATASET: {name}")
    print("=" * 50)

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

# 2 Проверяем период продаж
sales["Date"] = pd.to_datetime(
    sales["Date"],
    dayfirst=True
)

print("\nSales date range:")
print("Start:", sales["Date"].min())
print("End:", sales["Date"].max())


# 3 Анализ пропущенных значений по годам
features["Date"] = pd.to_datetime(
    features["Date"],
    dayfirst=True
)

features["Year"] = features["Date"].dt.year

markdown_columns = [
    "MarkDown1",
    "MarkDown2",
    "MarkDown3",
    "MarkDown4",
    "MarkDown5"
]

print("\nMissing values by year:")

for year, group in features.groupby("Year"):
    print(f"\nYear: {year}")
    print(group[markdown_columns].isnull().sum())

print("\nMissing values percentage:")

print(
    (features.isnull().sum() / len(features) * 100)
    .round(2)
)



# 4 Анализ целевой переменной Weekly_Sales

print("\nWeekly Sales Statistics:")
print(sales["Weekly_Sales"].describe())

print("\nNegative sales:")
print((sales["Weekly_Sales"] < 0).sum())

print("\nZero sales:")
print((sales["Weekly_Sales"] == 0).sum())

print("\nPositive sales:")
print((sales["Weekly_Sales"] > 0).sum())



# 5 Проверка ключей перед объединением

print("\nChecking merge keys:")

print(
    "Duplicate Store + Date in Features:",
    features.duplicated(subset=["Store", "Date"]).sum()
)

print(
    "Duplicate Store in Stores:",
    stores.duplicated(subset=["Store"]).sum()
)

# Проверяем соответствие магазинов
print(
    "Stores in Sales:",
    sales["Store"].nunique()
)

print(
    "Stores in Features:",
    features["Store"].nunique()
)

print(
    "Stores in Stores:",
    stores["Store"].nunique()
)

# Проверяем соответствие дат
print(
    "Sales dates:",
    sales["Date"].nunique()
)

print(
    "Features dates:",
    features["Date"].nunique()
)



# 6 Объединение трёх таблиц

# Объединяем продажи и внешние факторы
merged_data = pd.merge(
    sales,
    features,
    on=["Store", "Date"],
    how="left",
    suffixes=("", "_feature"),
    validate="many_to_one"
)

# Объединяем с информацией о магазинах
merged_data = pd.merge(
    merged_data,
    stores,
    on="Store",
    how="left",
    validate="many_to_one"
)

# Проверяем результат
print("\nMERGED DATA")
print("Shape:", merged_data.shape)

print("\nFirst 5 rows:")
print(merged_data.head())

print("\nMissing values after merging:")
print(merged_data.isnull().sum())

print("\nUnmatched sales rows:")
print(merged_data["Temperature"].isnull().sum())



# 7 Проверка совпадения праздничных признаков
print("\nHoliday columns comparison:")
print(
    (
        merged_data["IsHoliday"]
        == merged_data["IsHoliday_feature"]
    ).all()
)

# Удаляем дублирующий столбец
merged_data = merged_data.drop(columns=["IsHoliday_feature"])

# Сортируем данные по дате
merged_data = merged_data.sort_values(
    by=["Date", "Store", "Dept"]
).reset_index(drop=True)

print("\nFinal dataset:")
print("Shape:", merged_data.shape)
print("Columns:", merged_data.columns.tolist())

print("\nDate range:")
print("Start:", merged_data["Date"].min())
print("End:", merged_data["Date"].max())



# ==========================================
#  8 FEATURE ENGINEERING
# ==========================================

# Создаем временные признаки
merged_data["Month"] = merged_data["Date"].dt.month
merged_data["Week"] = merged_data["Date"].dt.isocalendar().week.astype(int)
merged_data["Day"] = merged_data["Date"].dt.day

# Проверяем новые признаки
print("\nFEATURE ENGINEERING")
print(merged_data[["Date", "Year", "Month", "Week", "Day"]].head(10))

print("\nNew dataset shape:")
print(merged_data.shape)

print("\nMissing values:")
print(merged_data.isnull().sum())




# ==========================================
# 9 MISSING VALUES ANALYSIS
# ==========================================

markdown_columns = [
    "MarkDown1",
    "MarkDown2",
    "MarkDown3",
    "MarkDown4",
    "MarkDown5"
]

print("\nMARKDOWN MISSING VALUES ANALYSIS")

for column in markdown_columns:
    missing = merged_data[column].isnull().sum()
    available = merged_data[column].notnull().sum()
    percentage = merged_data[column].isnull().mean() * 100

    print(f"\n{column}")
    print("Missing:", missing)
    print("Available:", available)
    print(f"Missing percentage: {percentage:.2f}%")




# ==========================================
# 10 MISSING VALUES HANDLING
# ==========================================

# Заполняем пропуски MarkDown нулями
# Допущение: отсутствие значения трактуется
# как отсутствие зарегистрированной акции.

merged_data[markdown_columns] = (
    merged_data[markdown_columns].fillna(0)
)

print("\nAFTER MISSING VALUES HANDLING")

print("\nMissing values:")
print(merged_data.isnull().sum())

print("\nMarkdown statistics:")
print(merged_data[markdown_columns].describe())



# ==========================================
# 11 CATEGORICAL ENCODING
# ==========================================

# Преобразуем категориальный признак Type
merged_data = pd.get_dummies(
    merged_data,
    columns=["Type"],
    dtype=int
)

print("\nAFTER ONE-HOT ENCODING")

print("Dataset shape:", merged_data.shape)

print("\nNew columns:")
print(merged_data.columns.tolist())

print("\nStore type columns:")
print(
    merged_data[
        ["Type_A", "Type_B", "Type_C"]
    ].head()
)



# ==========================================
# 12 PREPARING FEATURES (X) AND TARGET (y)
# ==========================================

# Удаляем Date, потому что временные признаки
# Year, Month, Week и Day уже созданы
X = merged_data.drop(
    columns=["Weekly_Sales", "Date"]
)

# Целевая переменная
y = merged_data["Weekly_Sales"]

print("\nFEATURES AND TARGET")

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget sample:")
print(y.head())

print("\nData types:")
print(X.dtypes)




# ==========================================
# 13 TRAIN / TEST SPLIT (TIME-BASED, BY DATE)
# ==========================================

# Получаем уникальные даты в хронологическом порядке
unique_dates = sorted(merged_data["Date"].unique())

# Определяем границу разделения по датам
split_date_index = int(len(unique_dates) * 0.8)
split_date = unique_dates[split_date_index]

# Обучение: все даты до границы
train_data = merged_data[
    merged_data["Date"] < split_date
]

# Тестирование: дата границы и все последующие даты
test_data = merged_data[
    merged_data["Date"] >= split_date
]

# Формируем X и y
X_train = train_data.drop(
    columns=["Weekly_Sales", "Date"]
)
y_train = train_data["Weekly_Sales"]

X_test = test_data.drop(
    columns=["Weekly_Sales", "Date"]
)
y_test = test_data["Weekly_Sales"]

print("\nTIME-BASED TRAIN / TEST SPLIT")

print("Split date:", split_date)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

print("\nTraining date range:")
print(train_data["Date"].min(), "to", train_data["Date"].max())

print("\nTesting date range:")
print(test_data["Date"].min(), "to", test_data["Date"].max())

print("\nDate overlap:")
print(
    set(train_data["Date"]).intersection(
        set(test_data["Date"])
    )
)
