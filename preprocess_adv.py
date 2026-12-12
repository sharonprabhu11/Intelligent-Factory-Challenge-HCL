from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent
processed = folder / "data" / "processed"

H = pd.Timedelta(hours=48)

columns = [
    "temperature_c",
    "vibration_mm_s",
    "pressure_psi",
    "rpm",
    "motor_current_a",
    "load_fraction",
]

# 1. Read the cleaned files.
data = pd.read_csv(processed / "machine_sensor_history.csv")
maintenance = pd.read_csv(processed / "maintenance_and_incidents.csv")

data["timestamp"] = pd.to_datetime(data["timestamp"])
maintenance["event_timestamp"] = pd.to_datetime(
    maintenance["event_timestamp"]
)

print("\nBEFORE ADVANCED PREPROCESSING")
print("Sensor records:", len(data))
print("Machines:", data["machine_id"].nunique())
print("Columns:", len(data.columns))

# 2. Build historical features.
# Average simultaneous readings only for calculating history.
# Keep every original reading in the final output.
history = data.groupby(
    ["machine_id", "timestamp"], as_index=False
)[columns].mean()

feature_tables = []

for machine_id, machine in history.groupby("machine_id"):
    machine = machine.sort_values("timestamp").set_index("timestamp")
    values = machine[columns]

    # closed="left" excludes the current timestamp.
    rolling = values.rolling("24h", closed="left", min_periods=2)

    features = pd.concat(
        [
            values.shift(1).add_suffix("_lag1"),
            rolling.mean().add_suffix("_mean_24h"),
            rolling.std().add_suffix("_std_24h"),
        ],
        axis=1,
    )

    features["machine_id"] = machine_id
    feature_tables.append(features.reset_index())

data = data.merge(
    pd.concat(feature_tables, ignore_index=True),
    on=["machine_id", "timestamp"],
    how="left",
    validate="many_to_one",
)

# Compare current vibration with its previous 24-hour baseline.
std = data["vibration_mm_s_std_24h"].replace(0, float("nan"))
data["vibration_zscore"] = (
    data["vibration_mm_s"] - data["vibration_mm_s_mean_24h"]
) / std

# 3. Find the next strictly future failure for each reading.
failures = maintenance.loc[
    maintenance["record_type"] == "Failure",
    ["machine_id", "event_timestamp"],
].drop_duplicates()

failures = failures.rename(
    columns={"event_timestamp": "next_failure"}
)

data = pd.merge_asof(
    data.sort_values("timestamp"),
    failures.sort_values("next_failure"),
    by="machine_id",
    left_on="timestamp",
    right_on="next_failure",
    direction="forward",
    allow_exact_matches=False,
)

# Label 1 means a recorded failure occurs in (t, t + 24 hours].
data["failure_within_24h"] = (
    data["next_failure"] <= data["timestamp"] + H
).astype("Int64")

# Near the dataset end, an incomplete window cannot prove label 0.
end = data["timestamp"].max()
incomplete = data["timestamp"] + H > end

data.loc[
    incomplete & data["failure_within_24h"].eq(0),
    "failure_within_24h",
] = pd.NA

# Future failure timestamps are used only to create labels.
data = data.drop(columns="next_failure")

# 4. Split by shared timestamps across all machines.
timestamps = data["timestamp"].sort_values().unique()
validation_start = pd.Timestamp(timestamps[int(len(timestamps) * 0.70)])
test_start = pd.Timestamp(timestamps[int(len(timestamps) * 0.85)])

data["split"] = "train"
data.loc[data["timestamp"] >= validation_start, "split"] = "validation"
data.loc[data["timestamp"] >= test_start, "split"] = "test"

# Exclude windows that reach into the next split.
crosses_boundary = (
    (
        data["split"].eq("train")
        & (data["timestamp"] + H >= validation_start)
    )
    | (
        data["split"].eq("validation")
        & (data["timestamp"] + H >= test_start)
    )
)

data.loc[
    crosses_boundary | data["failure_within_24h"].isna(),
    "split",
] = "excluded"

# 5. Save and print the results.
data = data.sort_values(["machine_id", "timestamp"])
output = processed / "machine_features.csv"
data.to_csv(output, index=False)

print("\nAFTER ADVANCED PREPROCESSING")
print("Sensor records:", len(data))
print("Columns:", len(data.columns))
print("Failure events:", len(failures))
print("Label horizon:", H)
print("Validation starts:", validation_start)
print("Test starts:", test_start)

print("\nRECORDS AND LABELS BY SPLIT")
for split in ["train", "validation", "test", "excluded"]:
    rows = data[data["split"] == split]
    labels = rows["failure_within_24h"]

    print(f"\n{split.upper()}")
    print("Records:", len(rows))
    print("Positive labels:", labels.eq(1).sum())
    print("Negative labels:", labels.eq(0).sum())
    print("Unknown labels:", labels.isna().sum())

    if split != "excluded" and labels.notna().any():
        print(f"Positive-label rate: {labels.mean():.2%}")

print("\nSaved to:", output)