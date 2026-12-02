import numpy as np
import pandas as pd
import tensorflow as tf
keras = tf.keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
layers = keras.layers

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

test_passenger_ids = test["PassengerId"].copy()

train["is_train"] = 1
test["is_train"] = 0
test["Survived"] = np.nan  # placeholder so columns line up

full = pd.concat([train, test], axis=0, ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Feature engineering (same as the XGBoost version, for a fair comparison)
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.")
    rare_titles = [
        "Lady", "Countess", "Capt", "Col", "Don", "Dr", "Major", "Rev",
        "Sir", "Jonkheer", "Dona",
    ]
    df["Title"] = df["Title"].replace(rare_titles, "Rare")
    df["Title"] = df["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    df["Deck"] = df["Cabin"].str[0]
    df["Deck"] = df["Deck"].fillna("U")

    df["Age"] = df.groupby(["Title", "Pclass"])["Age"].transform(
        lambda x: x.fillna(x.median())
    )
    df["Age"] = df["Age"].fillna(df["Age"].median())

    df["Fare"] = df.groupby("Pclass")["Fare"].transform(
        lambda x: x.fillna(x.median())
    )
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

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

X = train_df[feature_cols].astype(np.float32)
y = train_df["Survived"].astype(int).values
X_test = test_df[feature_cols].astype(np.float32)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# --- Scale features (important for neural networks, unlike tree models) ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 4. Build the model (ONLY 2 DENSE LAYERS)
# ---------------------------------------------------------------------------
def build_model(input_dim: int) -> keras.Model:
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),

        # First hidden layer
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        # Second hidden layer
        layers.Dense(32, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        # Output layer
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model

# ---------------------------------------------------------------------------
# 5. Train with early stopping + LR reduction
# ---------------------------------------------------------------------------
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=30, restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6
    ),
]

# Build model instance
model = build_model(X_train_scaled.shape[1])

history = model.fit(
    X_train_scaled, y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=300,
    batch_size=32,
    callbacks=callbacks,
    verbose=0,
)

print(f"Training stopped after {len(history.history['loss'])} epochs")

# ---------------------------------------------------------------------------
# 6. Evaluate on held-out validation split
# ---------------------------------------------------------------------------
val_loss, val_acc = model.evaluate(X_val_scaled, y_val, verbose=0)
print(f"\nValidation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}\n")

val_pred_probs = model.predict(X_val_scaled, verbose=0).ravel()
val_preds = (val_pred_probs >= 0.5).astype(int)

print("Classification Report:")
print(classification_report(y_val, val_preds))
print("Confusion Matrix:")
print(confusion_matrix(y_val, val_preds))

# ---------------------------------------------------------------------------
# 7. Refit on ALL training data (train + val), then predict on test set
# ---------------------------------------------------------------------------
X_full_scaled = scaler.fit_transform(X)
X_test_scaled_final = scaler.transform(X_test)

final_model = build_model(X_full_scaled.shape[1])
final_model.fit(
    X_full_scaled, y,
    epochs=len(history.history["loss"]),  # reuse the epoch count found above
    batch_size=32,
    verbose=0,
)

test_pred_probs = final_model.predict(X_test_scaled_final, verbose=0).ravel()
test_preds = (test_pred_probs >= 0.5).astype(int)

# ---------------------------------------------------------------------------
# 8. Write submission file (same format as gender_submission.csv)
# ---------------------------------------------------------------------------
submission = pd.DataFrame({
    "PassengerId": test_passenger_ids,
    "Survived": test_preds,
})
submission.to_csv("submission.csv", index=False)
print("\nSaved predictions to submission.csv")
print(submission.head())