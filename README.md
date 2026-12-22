# Medical Insurance Cost Prediction

A regression project that predicts individual medical insurance charges (USD) from age, sex, BMI, number of children, smoking status, and region. The notebook covers EDA, a leakage-safe preprocessing pipeline, a log-transformed target, a 4-model comparison with cross-validation, and hyperparameter tuning of tree-based models.

## Results

Final model: tuned Random Forest (`n_estimators=200`, `max_depth=5`, `min_samples_split=10`, `min_samples_leaf=2`), evaluated once on a held-out test set (20% of the data, 268 rows).

| Metric | Test set |
|---|---|
| RMSE | $4,206.24 |
| MAE | $1,940.53 |
| R² | 0.9037 |

### Model comparison (5-fold cross-validation on the training set)

| Model | Train RMSE | Val RMSE | Train R² | Val R² |
|---|---|---|---|---|
| Random Forest | 2,355 | 4,722 | 0.959 | 0.837 |
| HistGradientBoosting | 3,296 | 4,847 | 0.921 | 0.827 |
| Ridge | 8,307 | 8,397 | 0.496 | 0.475 |
| Linear Regression | 8,378 | 8,472 | 0.487 | 0.466 |

Tree-based models clearly outperform linear models, likely because they can capture the non-linear `smoker` × `bmi` interaction. After tuning, Random Forest and HistGradientBoosting are practically tied in validation RMSE (about 4,630).

## Key Findings from EDA

- **Smoking status is the strongest driver of charges:** the median charge is about $34,500 for smokers vs about $7,300 for non-smokers.
- **`bmi` matters mainly for smokers:** among smokers, those with BMI ≥ 30 have a mean charge of about $41,600 vs about $21,400 for BMI < 30.
- **`age` is the numeric feature most correlated with charges** (Spearman about 0.53).
- **`charges` is highly right-skewed** (skewness 1.52), so the target is log-transformed during training (`np.log1p`), and predictions are converted back to dollars.

## Approach

1. **Data quality checks:** no missing values; 1 duplicate row found.
2. **EDA:** skewness, histograms, boxplots, scatter plots (colored by smoker), count plots, Spearman correlation.
3. **Cleaning:** the duplicate row was dropped *before* the train/test split to avoid leakage.
4. **Preprocessing:** `Pipeline` + `ColumnTransformer`, fitted on training data only.
   - Numeric (`age`, `bmi`, `children`): `StandardScaler`
   - Categorical (`sex`, `region`): one-hot encoding
   - Binary (`smoker`): ordinal encoding (no = 0, yes = 1)
5. **Target transform:** `TransformedTargetRegressor` with `log1p` / `expm1`.
6. **Model comparison:** Linear Regression, Ridge, Random Forest, HistGradientBoosting with 5-fold CV.
7. **Tuning:** `RandomizedSearchCV` (20 iterations, 5-fold CV, RMSE) on Random Forest and HistGradientBoosting.
8. **Final evaluation:** RMSE, MAE, R², and an actual-vs-predicted plot on the test set.

## Dataset

[Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) on Kaggle: 1,338 rows, 6 features and 1 target (`charges`). The data originates from *Machine Learning with R* by Brett Lantz. See [`data/README.md`](data/README.md) for column descriptions and attribution.

## Project Structure

```
insurance-cost-prediction/
├── README.md
├── requirements.txt
├── notebooks/
│   └── Medical_Insurance_Cost.ipynb
└── data/
    ├── README.md
    └── insurance.csv
```

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/naaresn/insurance-cost-prediction.git
cd insurance-cost-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open the notebook
jupyter notebook notebooks/Medical_Insurance_Cost.ipynb
```

The notebook was written in Google Colab and reads the data from `/content/insurance.csv`. When running locally, change that line to:

```python
df = pd.read_csv("../data/insurance.csv")
```

**Reproducibility note:** the results above were produced with scikit-learn 1.9.1 and pandas 3.0.6. Random seeds are fixed, but exact numbers for tree-based models can vary slightly across library versions.

## Limitations and Next Steps

- Only the tuned Random Forest was evaluated on the test set, although HistGradientBoosting scored equally well in validation.
- Try an explicit `smoker` × `bmi` interaction feature (or a `bmi >= 30` flag), which could also help linear models.
- Add feature importance / SHAP and a residual analysis of the largest errors.
- Save the final pipeline with `joblib` and build a small demo app.

## License and Attribution

The dataset is licensed as follows (per its Kaggle page):

- Database: [Open Database License (ODbL) v1.0](http://opendatacommons.org/licenses/odbl/1.0/)
- Contents: [Database Contents License (DbCL) v1.0](http://opendatacommons.org/licenses/dbcl/1.0/)

The data originates from *Machine Learning with R* by Brett Lantz. See [`data/README.md`](data/README.md) for details.
