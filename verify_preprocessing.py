import json
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing import preprocess_patient

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"        # change if your two CSVs live elsewhere

# keep_default_na=False: otherwise the literal string "None" becomes NaN
rows = pd.read_csv(DATA_DIR / "diabetic_data_processed.csv", keep_default_na=False)
encoded = pd.read_csv(DATA_DIR / "X_features.csv")

with open(BASE_DIR / "models" / "feature_columns.json") as f:
    feature_columns = json.load(f)

assert len(rows) == len(encoded), f"Row counts differ: {len(rows)} vs {len(encoded)}"
assert list(encoded.columns) == feature_columns, "Column order differs from feature_columns.json"

# Not API inputs. Dropping the engineered ones forces preprocess_patient to build them itself.
DROP = [
    "encounter_id", "patient_nbr", "readmitted", "readmitted_30d",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "total_prior_visits", "had_prior_inpatient", "num_med_changes",
    "num_meds_prescribed", "diag_1_category", "diag_2_category", "diag_3_category",
]

def clean(v):
    # simulate a client that sends clean strings
    return v.strip() if isinstance(v, str) else v

rng = np.random.default_rng(42)
sample = rng.choice(len(rows), size=500, replace=False)

failures = []
for i in sample:
    record = rows.iloc[i].drop(labels=DROP, errors="ignore").to_dict()
    patient = {k: clean(v) for k, v in record.items()}

    actual = preprocess_patient(patient, feature_columns).iloc[0].to_numpy(dtype=float)
    expected = encoded.iloc[i].to_numpy(dtype=float)

    bad = ~np.isclose(actual, expected, atol=1e-6)
    if bad.any():
        failures.append((int(i), [feature_columns[j] for j in np.where(bad)[0]]))

print(f"Tested: {len(sample)} | Failed: {len(failures)}")
for i, cols in failures[:5]:
    print(f"Row {i} mismatched on: {cols}")
if not failures:
    print("SUCCESS: API preprocessing matches training exactly.")