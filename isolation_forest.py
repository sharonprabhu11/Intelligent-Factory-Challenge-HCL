
import os
import json
import joblib
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline


# 1. Load the processed feature dataset
df = pd.read_csv(
    "data/processed/machine_features.csv",
    parse_dates=["timestamp"]
)

print("Dataset shape:", df.shape)


# 2. Select features for anomaly detection
FEATURES = [
    "age_years",

    # Current sensor readings
    "temperature_c",
    "vibration_mm_s",
    "pressure_psi",
    "rpm",
    "motor_current_a",
    "load_fraction",

    # Previous readings
    "temperature_c_lag1",
    "vibration_mm_s_lag1",
    "pressure_psi_lag1",
    "rpm_lag1",
    "motor_current_a_lag1",
    "load_fraction_lag1",

    # Previous 24-hour averages
    "temperature_c_mean_24h",
    "vibration_mm_s_mean_24h",
    "pressure_psi_mean_24h",
    "rpm_mean_24h",
    "motor_current_a_mean_24h",
    "load_fraction_mean_24h",

    # Previous 24-hour standard deviations
    "temperature_c_std_24h",
    "vibration_mm_s_std_24h",
    "pressure_psi_std_24h",
    "rpm_std_24h",
    "motor_current_a_std_24h",
    "load_fraction_std_24h"
]

print("Number of selected features:", len(FEATURES))


# 3. Create a folder to save our models
os.makedirs("models/isolation_forest", exist_ok=True)


# 4. Train one model for each machine type
machine_types = sorted(df["machine_type"].unique())

all_results = []

for machine_type in machine_types:

    print(f"\nTraining Isolation Forest for: {machine_type}")

    # Get readings belonging to this machine type
    machine_df = df[df["machine_type"] == machine_type].copy()

    # Use only the training partition for fitting
    train_df = machine_df[machine_df["split"] == "train"]

    X_train = train_df[FEATURES]

    print("Training readings:", len(X_train))

    # Build a pipeline: imputation followed by anomaly detection
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),

        ("isolation_forest", IsolationForest(
            n_estimators=200,
            contamination="auto",
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Train the model
    pipeline.fit(X_train)

    # Save the trained model
    model_path = (
        f"models/isolation_forest/{machine_type.lower()}_if.joblib"
    )
    joblib.dump(pipeline, model_path)

    # Score every reading of this machine type
    X_all = machine_df[FEATURES]

    # Higher score means more unusual
    anomaly_scores = -pipeline.decision_function(X_all)

    # Isolation Forest: -1 = anomaly, +1 = normal
    predictions = pipeline.predict(X_all)

    machine_results = machine_df[
        [
            "reading_id",
            "machine_id",
            "machine_type",
            "plant",
            "timestamp",
            "split",
            "failure_within_24h"
        ]
    ].copy()

    machine_results["anomaly_score"] = anomaly_scores
    machine_results["anomaly_flag"] = predictions == -1

    all_results.append(machine_results)

    print("Model saved:", model_path)
    print(
        "Anomalies identified:",
        int(machine_results["anomaly_flag"].sum())
    )


# 5. Combine results from all five models
results = pd.concat(all_results, ignore_index=True)

results = results.sort_values(
    ["machine_id", "timestamp"]
)

# 6. Save anomaly detection results
os.makedirs("data", exist_ok=True)

results.to_csv(
    "data/isolation_forest_results.csv",
    index=False
)

# Save the feature configuration
with open(
    "models/isolation_forest/features.json", "w"
) as f:
    json.dump(FEATURES, f, indent=4)


# 7. Display a summary
print("\n========== ISOLATION FOREST SUMMARY ==========")

print("\nResults by machine type:")

print(
    results.groupby("machine_type")["anomaly_flag"]
    .agg(["count", "sum", "mean"])
)

print("\nResults by dataset split:")

print(
    results.groupby("split")["anomaly_flag"]
    .agg(["count", "sum", "mean"])
)

print("\nSaved results to data/isolation_forest_results.csv")
