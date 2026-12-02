import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Пути к папкам проекта
BASE_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = BASE_DIR / "results" / "tables"
FIGURES_DIR = BASE_DIR / "results" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Загружаем результаты эксперимента
results = pd.read_csv(TABLES_DIR / "model_comparison.csv")

print("Загруженные результаты:")
print(results)

# Список метрик и их названия
metrics = {
    "MAE": "Mean Absolute Error (MAE)",
    "RMSE": "Root Mean Squared Error (RMSE)",
    "R2": "R-squared (R²)"
}

# Строим отдельный график для каждой метрики
for column, title in metrics.items():

    results_sorted = results.sort_values(
        by=column,
        ascending=(column != "R2")
    )

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        results_sorted["Model"],
        results_sorted[column]
    )

    plt.title(title)
    plt.xlabel("Machine Learning Models")
    plt.ylabel(column)
    plt.xticks(rotation=10)

    # Добавляем значения над столбцами
    for bar in bars:
        value = bar.get_height()

        if column == "R2":
            label = f"{value:.4f}"
        else:
            label = f"{value:,.2f}"

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            label,
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    # Сохраняем график
    filename = FIGURES_DIR / f"{column.lower()}_comparison.png"
    plt.savefig(filename, dpi=300)

    print(f"График сохранён: {filename}")

    plt.show()

print("\nAll visualizations created successfully!")