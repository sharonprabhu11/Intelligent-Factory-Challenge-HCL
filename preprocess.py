from pathlib import Path
from zipfile import ZipFile

import pandas as pd

folder = Path(__file__).resolve().parent

with ZipFile(folder / "Dataset.zip") as zip_file:
    sensors = pd.read_csv(zip_file.open("Dataset/01_machine_sensor_history.csv"))
    maintenance = pd.read_csv(zip_file.open("Dataset/02_maintenance_and_incidents.csv"))
    knowledge = zip_file.read("Dataset/03_engineering_knowledge_corpus.txt")

columns = ["temperature_c", "vibration_mm_s"]

print("\nBEFORE PREPROCESSING")
print("Sensor records:", len(sensors))
print("Maintenance records:", len(maintenance))
print("Duplicate sensor records:", sensors.duplicated().sum())
print("Duplicate maintenance records:", maintenance.duplicated().sum())
print("Missing sensor values:", sensors[columns].isna().sum().sum())

# Remove duplicate rows and sort by machine and time.
sensors = sensors.drop_duplicates().copy()
maintenance = maintenance.drop_duplicates().copy()

sensors["timestamp"] = pd.to_datetime(sensors["timestamp"])
maintenance["event_timestamp"] = pd.to_datetime(maintenance["event_timestamp"])

sensors = sensors.sort_values(["machine_id", "timestamp"], kind="stable")
maintenance = maintenance.sort_values(["machine_id", "event_timestamp"], kind="stable")

# Flag conflicting readings and missing values.
sensors["timestamp_conflict"] = sensors.duplicated(
    ["machine_id", "timestamp"], keep=False
)

for column in columns:
    sensors[column + "_missing"] = sensors[column].isna()

sensors[columns] = sensors.groupby("machine_id")[columns].ffill(limit=1)

# Save processed files.
output = folder / "data" / "processed"
output.mkdir(parents=True, exist_ok=True)

sensors.to_csv(output / "machine_sensor_history.csv", index=False)
maintenance.to_csv(output / "maintenance_and_incidents.csv", index=False)
(output / "engineering_knowledge_corpus.txt").write_bytes(knowledge)

print("\nAFTER PREPROCESSING")
print("Sensor records:", len(sensors))
print("Maintenance records:", len(maintenance))
print("Duplicate sensor records:", sensors.duplicated().sum())
print("Duplicate maintenance records:", maintenance.duplicated().sum())
print("Remaining missing sensor values:", sensors[columns].isna().sum().sum())
print("Readings with conflicting timestamps:", sensors["timestamp_conflict"].sum())
print("\nSaved to:", output)