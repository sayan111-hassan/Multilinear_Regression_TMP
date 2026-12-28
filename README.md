# Housing Price Prediction
by Samman Das, 5th Sem, Computer Science & Engineering Department

A Jupyter notebook walkthrough for estimating residential house prices with multiple linear regression. The project uses the supplied `Housing.csv` dataset and covers exploratory data analysis, preprocessing, feature selection, model diagnostics, evaluation, and a price-prediction utility.

## Project files

- `Housing.csv` — housing data used by the notebook.
- `Housing_Price_Prediction.ipynb` — end-to-end analysis and model.

## Dataset

The dataset contains a `price` target and 12 predictors:

- Numeric: `area`, `bedrooms`, `bathrooms`, `stories`, `parking`
- Yes/no indicators: `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`
- Categorical: `furnishingstatus`

The notebook checks for required columns and missing values before modeling. It maps yes/no values to 1/0 and one-hot encodes furnishing status, dropping the first category.

## Setup and run

Use Python 3 with Jupyter Notebook or JupyterLab. Install the required packages in your environment:

```bash
python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn statsmodels
```

Keep `Housing.csv` beside the notebook, then start Jupyter from this project folder and open `Housing_Price_Prediction.ipynb`. Run the cells from top to bottom.

## Modeling workflow

1. Explore target and predictor distributions, correlations, and price relationships.
2. Split data into training and test sets.
3. Fit a MinMax scaler on numeric and encoded predictors in the training set only. The target stays in the dataset's original price units.
4. Use Recursive Feature Elimination (RFE) to select an initial feature subset.
5. Apply OLS backward elimination to that RFE subset, dropping features with p-values above 0.05.
6. Inspect variance inflation factors and training residual diagnostics.
7. Evaluate predictions on the held-out test set using R², MAE, MSE, and RMSE.

In this notebook, RFE and backward elimination are sequential steps in one pipeline, not two independent models. The final equation uses scaled predictors and predicts price in the original units. Diagnostics are useful checks, not proof that model assumptions hold.

## Analysis and results

The supplied dataset has 545 records. In the notebook's 80/20 split (random seed 42), the RFE step retained `area`, `bathrooms`, `stories`, `basement`, `hotwaterheating`, `airconditioning`, `parking`, and `prefarea`. Each retained predictor had an OLS p-value below 0.05, so backward elimination removed none. The displayed VIF values were approximately 1.04–1.30, indicating little multicollinearity among this selected subset for this training split.

Held-out test-set results from the notebook run:

| Model | R² | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Linear regression baseline (all encoded predictors) | 0.653 | — | — |
| RFE + OLS backward elimination | 0.627 | 1,017,722 | 1,372,562 |

The final model's errors are in the dataset's price units. Its test R² is lower than the all-feature baseline on this split, so the smaller feature set did not improve predictive performance here. This illustrates that feature selection based on training-set significance does not necessarily optimize test-set accuracy. The residual diagnostics also indicate departures from normality in the training residuals; interpret statistical inference cautiously.

These are results from one fixed split, not a guarantee of future accuracy. Metrics may change if the dataset, split, or library versions change. For a more robust performance estimate, consider repeated cross-validation and compare it with the baseline.

## Price calculator

After running all notebook cells, call `predict_house_price` with all raw feature values:

```python
estimate = predict_house_price(
    area=7420,
    bedrooms=4,
    bathrooms=2,
    stories=3,
    parking=2,
    mainroad="yes",
    guestroom="no",
    basement="no",
    hotwaterheating="no",
    airconditioning="yes",
    prefarea="yes",
    furnishingstatus="furnished",
)
print(f"Estimated price: {estimate:,.2f}")
```

Binary inputs must be `"yes"` or `"no"`. Furnishing status must be a category found in the dataset. The function applies the same encoding and training-fitted scaling as the model.
