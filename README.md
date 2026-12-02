# Car Insurance Claim Prediction: A Dual-Model Approach

This project implements a complete machine learning workflow to tackle two primary objectives in the car insurance domain:
1.  **Classification**: Predict whether a policyholder will file a claim (`CLAIM_FLAG`).
2.  **Regression**: For policyholders who do file a claim, predict the monetary amount of the claim (`CLM_AMT`).

The solution is built using Python and Scikit-learn, featuring a robust preprocessing pipeline, a comprehensive comparison of multiple machine learning models, and meticulous hyperparameter tuning to achieve the best possible performance.


## Project Overview

The goal is to build a dual-model system that first identifies high-risk customers likely to file a claim and then estimates the potential financial impact of such claims. This provides valuable insights for risk assessment, premium calculation, and resource allocation for insurance companies.

## Dataset

The project uses the `car_insurance_claim.csv` dataset, which contains anonymized customer data. Key features include:
- **Demographics**: `AGE`, `GENDER`, `EDUCATION`, `OCCUPATION`
- **Driving History**: `MVR_PTS` (Motor Vehicle Record Points), `CLM_FREQ` (Claim Frequency), `REVOKED`
- **Vehicle Information**: `CAR_USE`, `CAR_TYPE`, `CAR_AGE`, `BLUEBOOK` (Vehicle Value)
- **Financials**: `INCOME`, `HOME_VAL`
- **Target Variables**: `CLAIM_FLAG` (0 or 1), `CLM_AMT` (Claim Amount in USD)

## Project Workflow

The project follows a structured, multi-stage process from raw data to tuned models.

### 1. Data Cleaning and Preparation
- **Column Renaming**: Renamed columns to be more descriptive and Python-friendly.
- **Data Formatting**: Converted currency columns (e.g., `$67,349`) into numerical types.
- **Prefix Removal**: Cleaned categorical data by removing inconsistent prefixes (e.g., `z_No` -> `No`).
- **Duplicate Removal**: Dropped duplicate records.
- **Irrelevant Feature Removal**: Dropped non-predictive columns like `ID` and `BIRTH`.

### 2. Exploratory Data Analysis (EDA)
- Analyzed the correlation between features and the `is_claim` target using a heatmap.
- Visualized the distribution of numerical features to identify skewness.
- Investigated the balance of the target class, which was found to be imbalanced (approx. 26% positive class).

### 3. Preprocessing and Feature Engineering
A sophisticated preprocessing strategy was employed to prepare the data for modeling:
- **Stratified Splitting**: The data was split into training and testing sets using stratification on binned claim values to ensure a representative distribution of claim amounts in both sets.
- **Missing Value Imputation**:
  - **Numerical Features**: `KNNImputer` was used to fill missing values based on the values of the nearest neighbors.
  - **Categorical Features**: `SimpleImputer` (with `most_frequent` strategy) was used for missing categories.
- **Categorical Encoding**:
  - `OrdinalEncoder` for features with inherent order (e.g., `highest_education`).
  - `OneHotEncoder` for nominal features (e.g., `occupation`, `vehicle_type`). `drop='first'` was used to avoid multicollinearity.
- **Feature Transformation**: A square root transformation (`SqrtTransformer`) was applied to skewed numerical features to help models better handle their distribution.
- **Feature Scaling**: `StandardScaler` was used to scale all numerical features, ensuring that no single feature dominates due to its scale.
- **Multicollinearity Check**: Variance Inflation Factor (VIF) was used to detect and remove highly correlated features produced by one-hot encoding.

### 4. Modeling Part I: Claim Classification
- **Model Comparison**: A suite of 10 classifiers was evaluated using 10-fold cross-validation, including `LogisticRegression`, `RandomForestClassifier`, `XGBClassifier`, and `CatBoostClassifier`.
- **Best Model Selection**: `XGBoost` was identified as the top-performing model based on cross-validation accuracy and F1-score.
- **Hyperparameter Tuning**:
  - A broad search was conducted using `RandomizedSearchCV` with 2000 iterations.
  - A fine-grained search was performed using `GridSearchCV` around the best parameters found in the random search.
- **Evaluation**: The final tuned model was evaluated on the held-out test set using the weighted F1-score and a confusion matrix.

### 5. Modeling Part II: Claim Amount Regression
- **Data Filtering**: A separate dataset was created containing only instances where a claim was made (`new_claim_value > 0`).
- **Model Comparison**: 8 different regression models were benchmarked using 10-fold cross-validation, including `LinearRegression`, `RandomForestRegressor`, `SVR`, and `XGBRegressor`. The evaluation metric was Root Mean Squared Error (RMSE).
- **Best Model Selection**: `SGDRegressor` was chosen for its strong performance and efficiency.
- **Hyperparameter Tuning**: Both `RandomizedSearchCV` and `GridSearchCV` were used to find the optimal set of hyperparameters for the `SGDRegressor`.
- **Evaluation**: The final model's performance was measured on the test set using **RMSE** and **Mean Absolute Error (MAE)**.

## The Scikit-learn Preprocessing Pipeline

A key highlight of this project is the use of Scikit-learn's `Pipeline` and `ColumnTransformer` to create a single, unified preprocessing object. This pipeline encapsulates all the steps described above (imputation, encoding, scaling, etc.), ensuring:
- **Reproducibility**: The exact same transformations are applied to the training, validation, and test data.
- **No Data Leakage**: Transformations are learned only from the training data.
- **Simplicity**: The entire preprocessing workflow can be applied in a single `.fit_transform()` call.
- **Deployment-Ready**: The saved pipeline can be easily used in a production environment to process new, unseen data.

## Results

### Classification Model Performance (XGBoost)
- **Cross-Validation Weighted F1-Score (Tuned)**: **0.785**
- **Test Set Weighted F1-Score**: **0.766**
- The tuned XGBoost model significantly improved upon the baseline and demonstrates a strong ability to distinguish between customers who will and will not file a claim.

### Regression Model Performance (SGD Regressor)
- **Cross-Validation RMSE (Tuned)**: **$7,605**
- **Test Set RMSE**: **$8,378**
- **Test Set MAE**: **$3,556**
- The model provides a solid estimate of claim amounts, with an average prediction error of around $3,556.

## Project structure

```
.
├── notebooks/
│   └── car_insurance_claims_prediction.ipynb   # Full workflow: EDA, preprocessing, both models
└── data/
    └── car_insurance_claim.csv                  # Source dataset
```

## Requirements

To run this project, you need Python 3 and the following packages:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn statsmodels xgboost catboost
```

## How to Run
1.  Ensure you have all the required libraries installed.
2.  Open `notebooks/car_insurance_claims_prediction.ipynb` in Jupyter.
3.  Run the cells in order. The notebook performs all steps from data loading to model evaluation and prints the final results.

## Author

Built by [Khutso Sentsho](https://github.com/everybdyhateschrisss) - data engineer and consultant.

## Key Libraries Used
- **Data Manipulation**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`
- **Machine Learning & Preprocessing**: `scikit-learn`
- **Advanced Models**: `xgboost`, `catboost`
- **Statistical Analysis**: `statsmodels`
