import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# Keep PassengerId for the submission file, then combine train+test so that
# feature engineering (imputation, encoding) is consistent across both sets.
test_passenger_ids = test["PassengerId"].copy()

train["is_train"] = 1
test["is_train"] = 0
test["Survived"] = np.nan  # placeholder so columns line up

full = pd.concat([train, test], axis=0, ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Feature engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Title extracted from Name ---
    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.")
    rare_titles = [
        "Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev",
        "Sir", "Jonkheer", "Dona",
    ]
    df["Title"] = df["Title"].replace(rare_titles, "Rare")
    df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})

    # --- Family features ---
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    # --- Cabin deck (first letter); missing -> 'U' for Unknown ---
    df["Deck"] = df["Cabin"].str[0]
    df["Deck"] = df["Deck"].fillna("U")

    # --- Impute Age using median per Title/Pclass group ---
    df["Age"] = df.groupby(["Title", "Pclass"])["Age"].transform(
        lambda x: x.fillna(x.median())
    )
    df["Age"] = df["Age"].fillna(df["Age"].median())

    # --- Impute Fare (one missing value in test set) ---
    df["Fare"] = df.groupby("Pclass")["Fare"].transform(
        lambda x: x.fillna(x.median())
    )
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    # --- Impute Embarked with mode ---
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # --- Derived numeric features ---
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
    df["AgeBin"] = pd.cut(
        df["Age"], bins=[0, 12, 18, 35, 60, 100],
        labels=["Child", "Teen", "Adult", "MiddleAge", "Senior"],
    )
    df["FareBin"] = pd.qcut(df["Fare"], 4, labels=["Low", "Mid", "High", "VeryHigh"])

    return df


full = engineer_features(full)

# --- Encode categorical columns ---
categorical_cols = ["Sex", "Embarked", "Title", "Deck", "AgeBin", "FareBin"]
for col in categorical_cols:
    le = LabelEncoder()
    full[col] = le.fit_transform(full[col].astype(str))

feature_cols = [
    "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
    "Title", "FamilySize", "IsAlone", "Deck", "FarePerPerson",
    "AgeBin", "FareBin",
]

# ---------------------------------------------------------------------------
# 3. Split back into train / test
# ---------------------------------------------------------------------------
train_df = full[full["is_train"] == 1]
test_df = full[full["is_train"] == 0]

X = train_df[feature_cols]
y = train_df["Survived"].astype(int)
X_test = test_df[feature_cols]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------------------
# 4. Train XGBoost model
# ---------------------------------------------------------------------------
model = XGBClassifier(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=2,
    gamma=0.1,
    reg_alpha=0.01,
    reg_lambda=1.0,
    objective="binary:logistic",
    eval_metric="logloss",
    early_stopping_rounds=50,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False,
)

# ---------------------------------------------------------------------------
# 5. Evaluate on held-out validation split
# ---------------------------------------------------------------------------
val_preds = model.predict(X_val)
val_acc = accuracy_score(y_val, val_preds)
print(f"Validation Accuracy: {val_acc:.4f}\n")
print("Classification Report:")
print(classification_report(y_val, val_preds))
print("Confusion Matrix:")
print(confusion_matrix(y_val, val_preds))

# 5-fold cross-validation on the full training set for a more stable estimate
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_model = XGBClassifier(**{k: v for k, v in model.get_params().items()
                             if k != "early_stopping_rounds"})
cv_scores = cross_val_score(cv_model, X, y, cv=cv, scoring="accuracy")
print(f"\n5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# --- Feature importance ---
importance = pd.Series(model.feature_importances_, index=feature_cols)
importance = importance.sort_values(ascending=False)
print("\nFeature Importances:")
print(importance)

# ---------------------------------------------------------------------------
# 6. Refit on ALL training data, then predict on test set
# ---------------------------------------------------------------------------
final_model = XGBClassifier(**{k: v for k, v in model.get_params().items()
                                if k != "early_stopping_rounds"})
final_model.set_params(n_estimators=model.best_iteration + 1
                        if hasattr(model, "best_iteration") else 500)
final_model.fit(X, y)

test_preds = final_model.predict(X_test)

# ---------------------------------------------------------------------------
# 7. Write submission file (same format as gender_submission.csv)
# ---------------------------------------------------------------------------
submission = pd.DataFrame({
    "PassengerId": test_passenger_ids,
    "Survived": test_preds.astype(int),
})
submission.to_csv("submission.csv", index=False)
print("\nSaved predictions to submission.csv")
print(submission.head())