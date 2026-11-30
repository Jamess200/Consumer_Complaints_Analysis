# Consumer Complaints Analysis

An end-to-end data science project on the US Consumer Financial Protection Bureau (CFPB)
consumer complaints database: exploratory analysis, data cleaning, and classification models
that try to predict whether a consumer will dispute the company's response.

The full export is too large to read comfortably in one pass, so every script reads it in
500,000-row chunks.

## Data

The data is the public [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/).
Download the CSV export as `complaints.csv`. The data is not committed to this repository.

## Pipeline

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1. Explore | `scripts/EDA.py` | `data/complaints.csv` | `figures/EDA_figures/`, `summary/` |
| 2. Clean | `scripts/cleaning.py` | `complaints.csv` | `complaints_cleaned.csv` |
| 3. Model | `scripts/modeling.py` | `complaints_cleaned.csv` | `figures/model_outputs/` |

**Explore.** Profiles the raw file chunk by chunk: row count, date range, data types, missing
values per column, duplicates, distinct values, and the most common companies and issues.

**Clean.** Standardises column names, trims and normalises text, lower-cases the main
categorical columns, fills missing tags, and drops duplicate rows.

**Model.** Predicts `consumer_disputed?` (Yes/No) from six categorical fields: product,
sub-product, issue, submission channel, company response, and whether the response was timely.

## Exploratory analysis

| Complaints over time | Missing data by column |
|---|---|
| ![Complaints over time](figures/EDA_figures/complaints_over_time.png) | ![Missing data distribution](figures/EDA_figures/missing_data_distribution.png) |

| Most complained-about companies | Most frequent issues |
|---|---|
| ![Top 10 companies](figures/EDA_figures/top_10_companies.png) | ![Top 10 issues](figures/EDA_figures/top_10_issues.png) |

## Modelling approach

Disputes are the minority class, so the classes are imbalanced. The script:

1. Splits the data once into training (80%) and test (20%) sets, stratified on the target.
2. Fits a logistic regression on the original training data as a baseline.
3. Balances the **training data only** with SMOTE.
4. Fits logistic regression, Random Forest and XGBoost on the balanced training data.
5. Scores every model on the same untouched test set, which keeps the real class balance.

SMOTE is applied after the split on purpose. Resampling before the split would put synthetic
copies of training rows into the test set and make the scores look better than they are.

For each model the script prints a confusion matrix and classification report, and saves:

- ROC and precision-recall curves (`*_roc_*.png`, `*_pr_*.png`)
- XGBoost feature importance (`xgb_feature_importance.png`)
- A side-by-side table of ROC-AUC, average precision, and precision, recall and F1 for the
  disputed class (`model_comparison.csv`)

ROC-AUC and average precision are calculated from predicted probabilities, not from hard labels.

## Limitations

- The categorical fields are label-encoded, which gives them an arbitrary order. That suits the
  tree models but is a weak fit for logistic regression, and SMOTE interpolates between the codes.
  One-hot encoding with SMOTE-NC would be the next improvement.
- Only six structured fields are used. The free-text complaint narrative is not used.
- The dispute field is empty for many complaints. The script drops those rows, so the models
  only learn from complaints where it is filled in.

## Running it

```bash
pip install -r requirements.txt

python scripts/EDA.py        # expects data/complaints.csv
python scripts/cleaning.py   # expects complaints.csv, writes complaints_cleaned.csv
python scripts/modeling.py   # expects complaints_cleaned.csv
```

## Licence

MIT. See `LICENSE`.
