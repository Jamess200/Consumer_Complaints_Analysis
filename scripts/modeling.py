import sys

import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    average_precision_score, RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from pathlib import Path

# === FILE PATHS ===
# Usage: python scripts/modeling.py [path/to/complaints_cleaned.csv]
file_path = sys.argv[1] if len(sys.argv) > 1 else 'complaints_cleaned.csv'
figures_path = Path("figures/model_outputs")
figures_path.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# === SAVE PLOT FUNCTION ===
def save_plot(fig, filename):
    fig.savefig(figures_path / filename, dpi=300)
    plt.close(fig)

# === EVALUATE A FITTED MODEL ON THE HELD-OUT TEST SET ===
results = []

def evaluate(model, name, stage, short_name, when, X_test, y_test):
    """Print metrics, save ROC and PR curves, and record a row for the comparison table."""
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, probs)
    avg_precision = average_precision_score(y_test, probs)
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)

    print(f"\n {name} ({stage}):")
    print(confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds, zero_division=0))
    print(f" ROC-AUC: {roc_auc:.4f}")
    print(f" Average precision: {avg_precision:.4f}")

    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_test, probs, name=name, ax=ax)
    ax.set_title(f"{name} ROC ({stage})")
    save_plot(fig, f"{short_name}_roc_{when}.png")

    fig, ax = plt.subplots()
    PrecisionRecallDisplay.from_predictions(y_test, probs, name=name, ax=ax)
    ax.set_title(f"{name} PR ({stage})")
    save_plot(fig, f"{short_name}_pr_{when}.png")

    results.append({
        "model": name,
        "training_data": stage,
        "roc_auc": round(roc_auc, 4),
        "average_precision": round(avg_precision, 4),
        "disputed_precision": round(report["1"]["precision"], 4),
        "disputed_recall": round(report["1"]["recall"], 4),
        "disputed_f1": round(report["1"]["f1-score"], 4),
    })

# === FEATURES AND TARGET ===
features = [
    'product', 'sub_product', 'issue', 'submitted_via',
    'company_response_to_consumer', 'timely_response?'
]
target = 'consumer_disputed?'


def normalise(name):
    return name.strip().lower().replace(" ", "_").replace("-", "_")


# === LOAD DATA IN CHUNKS ===
# Only the columns the model needs are read, which keeps memory use low on the full file.
chunk_size = 500_000
needed = set(features + [target])
chunks = []

print(" Loading cleaned data in chunks...")
reader = pd.read_csv(file_path, chunksize=chunk_size, usecols=lambda c: normalise(c) in needed, dtype=str)
for chunk in tqdm(reader, desc="Reading Chunks"):
    chunks.append(chunk)

df = pd.concat(chunks, ignore_index=True)
df.columns = [normalise(c) for c in df.columns]
missing = needed - set(df.columns)
if missing:
    raise ValueError(f"Columns missing from {file_path}: {sorted(missing)}")
print(f" Data loaded: {len(df):,} rows.")

# === CLEAN TARGET COLUMN ===
df = df.dropna(subset=['consumer_disputed?'])
df = df[df['consumer_disputed?'].isin(['Yes', 'No'])]
df['consumer_disputed_binary'] = df['consumer_disputed?'].map({'Yes': 1, 'No': 0})

# === FEATURES ===
df = df.dropna(subset=features)

# === ENCODING ===
label_encoders = {}
for col in features:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# === TRAIN / TEST SPLIT ===
# Split once, before any resampling. The test set keeps the real class balance
# and is never seen by SMOTE, so every model below is scored on the same real data.
X = df[features]
y = df['consumer_disputed_binary']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"\n Train rows: {len(X_train):,} | Test rows: {len(X_test):,}")
print(f" Disputed share in training data: {y_train.mean():.3f}")

# === LOGISTIC REGRESSION BEFORE SMOTE ===
print("\n BEFORE Upsampling — Logistic Regression")
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
evaluate(log_reg, "Logistic Regression", "Before Upsampling", "logreg", "before", X_test, y_test)

# === UPSAMPLING WITH SMOTE (TRAINING DATA ONLY) ===
print("\n Upsampling the training data with SMOTE...")
smote = SMOTE(random_state=RANDOM_STATE)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
print(f" Training rows after SMOTE: {len(X_train_bal):,}")

# === LOGISTIC REGRESSION AFTER SMOTE ===
print("\n AFTER Upsampling — Logistic Regression")
log_reg_bal = LogisticRegression(max_iter=1000)
log_reg_bal.fit(X_train_bal, y_train_bal)
evaluate(log_reg_bal, "Logistic Regression", "After SMOTE", "logreg", "after", X_test, y_test)

# === RANDOM FOREST AFTER SMOTE ===
print("\n AFTER Upsampling — Random Forest")
rf_clf = RandomForestClassifier(
    n_estimators=100, max_depth=12, min_samples_leaf=50,
    n_jobs=-1, random_state=RANDOM_STATE
)
rf_clf.fit(X_train_bal, y_train_bal)
evaluate(rf_clf, "Random Forest", "After SMOTE", "rf", "after", X_test, y_test)

# === XGBOOST AFTER SMOTE ===
print("\n AFTER Upsampling — XGBoost")
xgb_clf = xgb.XGBClassifier(
    eval_metric='logloss', tree_method='hist',
    n_jobs=-1, random_state=RANDOM_STATE
)
xgb_clf.fit(X_train_bal, y_train_bal)
evaluate(xgb_clf, "XGBoost", "After SMOTE", "xgb", "after", X_test, y_test)

fig, ax = plt.subplots(figsize=(10, 6))
xgb.plot_importance(xgb_clf, importance_type='gain', ax=ax)
ax.set_title("Feature Importance (XGBoost)")
fig.tight_layout()
save_plot(fig, "xgb_feature_importance.png")

# === MODEL COMPARISON TABLE ===
comparison = pd.DataFrame(results)
comparison.to_csv(figures_path / "model_comparison.csv", index=False)
print("\n Model comparison (all scored on the same held-out test set):")
print(comparison.to_string(index=False))
print(f"\n Saved figures and model_comparison.csv to: {figures_path}")
