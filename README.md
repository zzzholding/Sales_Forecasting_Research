# Sales Forecasting Research

## Project Overview

This project compares three machine learning algorithms for forecasting retail sales:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

The experiment uses the Walmart Retail Sales dataset. The models are trained and evaluated under the same data-processing and chronological train/test split conditions.

**Research topic:** Comparative Analysis of Machine Learning Algorithms for Sales Forecasting

## Research Objectives

1. Prepare and combine the Walmart sales, features, and stores datasets.
2. Train Linear Regression, Random Forest, and Gradient Boosting models.
3. Evaluate the models using MAE, RMSE, and R².
4. Compare model performance on a chronological test set.
5. Examine Random Forest feature importance and prediction errors.

## Dataset

The project expects these three CSV files in `data/raw/`:

```text
data/
└── raw/
    ├── sales data-set.csv
    ├── Features data set.csv
    └── stores data-set.csv
```

The dataset contains weekly sales records for Walmart stores and departments, together with store characteristics and additional features.

The raw dataset is not included in this repository by default. Obtain it from the dataset's original source and place the three CSV files in `data/raw/`. Check the source's licence and terms before redistributing the data.

## Project Structure

```text
Sales_Forecasting_Research/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── data_preprocessing.py
│   ├── train_models.py
│   ├── evaluate_models.py
│   ├── visualize_results.py
│   └── feature_importance.py
├── results/
│   ├── figures/
│   └── tables/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

Some files or folders may be added as the research develops.

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Sales_Forecasting_Research
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Add the dataset

Place the three required CSV files in `data/raw/`, using the filenames listed in the Dataset section.

## Run the Project

Run the main project entry point:

```bash
python main.py
```

Run the model training and evaluation script:

```bash
python src/train_models.py
```

Other scripts can be run separately when needed:

```bash
python src/data_preprocessing.py
python src/feature_importance.py
python src/visualize_results.py
```

Run only the scripts that exist in your local copy of the repository.

## Experimental Method

- The three source CSV files are merged using their store, date, and store identifier fields.
- Date-derived features are created, and store type is one-hot encoded.
- Missing values in the Markdown columns are filled with zero in the current experiment.
- The target variable is `Weekly_Sales`.
- Data is split chronologically by unique dates: earlier dates for training and later dates for testing.
- All three models are evaluated on the same test period.

The current split used in the experiment is:

- **Training period:** 2010-02-05 to 2012-04-06
- **Testing period:** 2012-04-13 to 2012-10-26

## Experimental Results

The current experiment produced the following results:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 1,797.20 | 3,768.68 | 0.9705 |
| Gradient Boosting | 6,671.11 | 10,415.62 | 0.7750 |
| Linear Regression | 14,533.00 | 20,890.71 | 0.0949 |

For MAE and RMSE, lower values indicate smaller prediction errors. For R², a higher value indicates that the model explains a larger proportion of the variation in the target on the test set.

**In this experiment, Random Forest achieved the best results across all three evaluation metrics.** These findings apply to the dataset, features, split, and model settings used in this experiment; they do not establish that Random Forest is always the best forecasting algorithm.

## Generated Outputs

The experiment may generate:

- Model comparison table: `results/tables/model_comparison.csv`
- Random Forest predictions: `results/tables/random_forest_predictions.csv`
- Feature importance table: `results/tables/feature_importance.csv`
- Metric comparison charts in `results/figures/`
- Actual-versus-predicted and residual diagnostic charts in `results/figures/`

## Limitations

- The dataset covers a limited historical period (2010–2012).
- Only three machine learning algorithms are compared.
- Hyperparameter tuning is limited; results may change with different settings.
- The availability of Markdown features at the actual forecast time needs further consideration.
- The chronological test evaluates future dates for stores and departments represented in the dataset; it does not establish performance on unseen stores.

## Reproducibility and Research Integrity

The reported metrics are the outputs of the current experiment. If preprocessing, model parameters, dataset files, or the train/test split change, rerun the experiment and update the results in this README and the research report.

Do not commit virtual environments, credentials, or unrelated personal files. Keep the code, documented methodology, and generated research outputs version-controlled where practical.
