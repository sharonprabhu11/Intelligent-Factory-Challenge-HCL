import pandas as pd

H_HOURS = 48
ALERT_BUDGET_PER_DAY = 8
PREVENTION_RATE = 0.7
FEATURES_CSV = "data/processed/machine_features.csv"
MAINT_CSV = "data/processed/maintenance_and_incidents.csv"

maint = pd.read_csv(MAINT_CSV, parse_dates=["event_timestamp"])
failures = maint[maint.record_type == "Failure"]
C_FAIL = failures.recorded_cost_inr.mean()
C_INSPECT = maint[maint.record_type != "Failure"].recorded_cost_inr.mean()
