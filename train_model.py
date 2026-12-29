import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

DATA_PATH = "dataset/Lung Cancer.csv"
MODEL_DIR = "model"
REPORT_DIR = "reports"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

TARGET = "survived"

print("\n====================================")
print("       LUNG AI MODEL TRAINING")
print("====================================\n")

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ==========================================
# 3. DATA CLEANING
# ==========================================

print("\nCleaning dataset...")

df = df.drop_duplicates()

# Remove columns not suitable for prediction
drop_columns = [
    "id",
    "diagnosis_date",
    "treatment_type",
    "end_treatment_date"
]

df = df.drop(columns=drop_columns, errors="ignore")

# Remove rows with missing target
df = df.dropna(subset=[TARGET])

# Separate features and target
X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

print("Features:", X.shape[1])
print("Target distribution:")
print(y.value_counts())

# ==========================================
# 4. IDENTIFY COLUMN TYPES
# ==========================================

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category", "bool"]
).columns.tolist()

print("\nNumerical features:", numeric_features)
print("Categorical features:", categorical_features)

# ==========================================
# 5. PREPROCESSING
# ==========================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ==========================================
# 6. TRAIN TEST SPLIT
# ==========================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 7. DEFINE MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=300,
        class_weight=None,,
        solver="lbfgs"
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=12,
        min_samples_leaf=5,
        class_weight=None,
        ,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=80,
        max_depth=18,
        min_samples_leaf=5,
        class_weight=None,,
        n_jobs=-1,
        random_state=42
    )
}

# ==========================================
# 8. MODEL TRAINING AND EVALUATION
# ==========================================

results = []
best_model = None
best_score = -1
best_name = ""

print("\n====================================")
print("          TRAINING MODELS")
print("====================================")

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("Balanced Accuracy:", round(balanced_accuracy, 4))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Balanced Accuracy": balanced_accuracy
    })

    if f1 > best_score:
        best_score = f1
        best_model = pipeline
        best_name = name
        best_predictions = predictions

# ==========================================
# 9. SAVE BEST MODEL
# ==========================================

print("\n====================================")
print("          BEST MODEL")
print("====================================")

print("Best algorithm:", best_name)
print("Best F1 Score:", round(best_score, 4))

joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "lung_ai_model.joblib")
)

# ==========================================
# 10. SAVE MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(REPORT_DIR, "model_comparison.csv"),
    index=False
)

print("\nModel comparison:")
print(results_df.to_string(index=False))

# ==========================================
# 11. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_test,
    best_predictions,
    target_names=["Not Survived", "Survived"],
    output_dict=True,
    zero_division=0
)

with open(
    os.path.join(REPORT_DIR, "classification_report.json"),
    "w"
) as file:
    json.dump(report, file, indent=4)

# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

ConfusionMatrixDisplay.from_predictions(
    y_test,
    best_predictions,
    display_labels=["Not Survived", "Survived"],
    cmap="Blues"
)

plt.title("LUNG AI - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(REPORT_DIR, "confusion_matrix.png")
)

plt.close()

# ==========================================
# 13. SAVE TRAINING SUMMARY
# ==========================================

summary = {
    "dataset_records": len(df),
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "best_model": best_name,
    "best_f1_score": float(best_score),
    "target": TARGET,
    "dataset_type": "Synthetic"
}

with open(
    os.path.join(REPORT_DIR, "training_summary.json"),
    "w"
) as file:
    json.dump(summary, file, indent=4)

print("\n====================================")
print("       TRAINING COMPLETED!")
print("====================================")

print("\nSaved files:")
print("1. model/lung_ai_model.joblib")
print("2. reports/model_comparison.csv")
print("3. reports/classification_report.json")
print("4. reports/confusion_matrix.png")
print("5. reports/training_summary.json")

print("\nLUNG AI MODEL IS READY!")