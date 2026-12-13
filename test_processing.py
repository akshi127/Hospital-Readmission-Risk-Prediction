import json
from pathlib import Path

from preprocessing import preprocess_patient

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "models" / "feature_columns.json") as f:
    feature_columns = json.load(f)

patient = {
    "age": "[70-80)",
    "gender": "Female",
    "race": "Caucasian",
    "admission_type_desc": "Emergency",
    "admission_source_desc": "Physician Referral",
    "discharge_disposition_desc": "Discharged to home",
    "time_in_hospital": 3,
    "num_lab_procedures": 44,
    "num_procedures": 1,
    "num_medications": 12,
    "number_diagnoses": 7,
    "number_outpatient": 0,
    "number_emergency": 0,
    "number_inpatient": 1,
    "diag_1": "410",
    "diag_2": "250.01",
    "diag_3": "486",
    "max_glu_serum": "None",
    "A1Cresult": ">7",
    "change": "Ch",
    "diabetesMed": "Yes",
    "medical_specialty": "Cardiology",
}

X = preprocess_patient(patient, feature_columns)

assert X.shape == (1, len(feature_columns)), X.shape
assert X.isna().sum().sum() == 0
assert X["age"].iloc[0] == 7                        # "[70-80)" is index 7
assert X["total_prior_visits"].iloc[0] == 1
assert X["had_prior_inpatient"].iloc[0] == 1
assert X["num_meds_prescribed"].iloc[0] == 0
assert X["diag_1_category_Circulatory"].iloc[0] == 1    # ICD-9 410
assert X["insulin_No"].iloc[0] == 1                     # medication default applied

# a stray space in a category must not change the result
a = preprocess_patient({**patient, "admission_source_desc": "Emergency Room"}, feature_columns)
b = preprocess_patient({**patient, "admission_source_desc": " Emergency Room"}, feature_columns)
assert a.equals(b)

print("Active features:", X.columns[X.iloc[0] != 0].tolist())
print("All tests passed")