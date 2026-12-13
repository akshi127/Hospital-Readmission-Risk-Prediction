import json
import re
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from preprocessing import preprocess_patient, AGE_ORDER

app = FastAPI(title="30-Day Hospital Readmission Risk API")

BASE_DIR = Path(__file__).resolve().parent

# Load everything once at startup
model = joblib.load(BASE_DIR / "models" / "xgboost_tuned_final.pkl")

with open(BASE_DIR / "models" / "feature_columns.json") as f:
    feature_columns = json.load(f)

with open(BASE_DIR / "models" / "thresholds.json") as f:
    _t = json.load(f)
TOP20_THRESHOLD = _t["top20_threshold"]
W = _t["scale_pos_weight"]

with open(BASE_DIR / "models" / "category_levels.json") as f:
    levels = json.load(f)


# ---- category validation (whitespace-insensitive) ----
def _key(s):
    return re.sub(r"\s+", "", str(s))


VALID = {col: {_key(v) for v in vals} for col, vals in levels.items()}


def check_categories(raw: dict):
    for col, valid in VALID.items():
        if col in raw and _key(raw[col]) not in valid:
            raise ValueError(
                f"Invalid value {raw[col]!r} for '{col}'. "
                f"Valid options: {levels[col]}"
            )


# ---- request schema ----
class Patient(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    # Demographics
    age: str = Field(..., examples=["[70-80)"])
    gender: str = Field(..., examples=["Female"])
    race: str = Field(default="Unknown", examples=["Caucasian"])

    # Admission details (description strings, not numeric IDs)
    admission_type_desc: str = Field(default="Unknown", examples=["Emergency"])
    admission_source_desc: str = Field(default="Unknown", examples=["Physician Referral"])
    discharge_disposition_desc: str = Field(
        default="Discharged to home", examples=["Discharged to home"]
    )

    # Stay details
    time_in_hospital: int = Field(..., examples=[3])
    num_lab_procedures: int = Field(..., examples=[44])
    num_procedures: int = Field(..., examples=[1])
    num_medications: int = Field(..., examples=[12])
    number_diagnoses: int = Field(..., examples=[7])

    # Prior visit history
    number_outpatient: int = Field(..., examples=[0])
    number_emergency: int = Field(..., examples=[0])
    number_inpatient: int = Field(..., examples=[1])

    # Diagnosis codes (raw ICD-9 strings, grouped internally)
    diag_1: str = Field(..., examples=["410"])
    diag_2: str = Field(..., examples=["250.01"])
    diag_3: str = Field(..., examples=["486"])

    # Labs
    max_glu_serum: str = Field(default="None", examples=["None"])
    A1Cresult: str = Field(default="None", examples=[">7"])

    # Diabetes management
    change: str = Field(default="No", examples=["Ch"])
    diabetesMed: str = Field(default="No", examples=["Yes"])
    medical_specialty: str = Field(default="Unknown", examples=["Cardiology"])

    # Medications (default "No" = not prescribed)
    metformin: str = "No"
    repaglinide: str = "No"
    nateglinide: str = "No"
    chlorpropamide: str = "No"
    glimepiride: str = "No"
    acetohexamide: str = "No"
    glipizide: str = "No"
    glyburide: str = "No"
    tolbutamide: str = "No"
    pioglitazone: str = "No"
    rosiglitazone: str = "No"
    acarbose: str = "No"
    miglitol: str = "No"
    troglitazone: str = "No"
    tolazamide: str = "No"
    examide: str = "No"
    citoglipton: str = "No"
    insulin: str = Field(default="No", examples=["Steady"])
    glyburide_metformin: str = Field(default="No", alias="glyburide-metformin")
    glipizide_metformin: str = Field(default="No", alias="glipizide-metformin")
    glimepiride_pioglitazone: str = Field(default="No", alias="glimepiride-pioglitazone")
    metformin_rosiglitazone: str = Field(default="No", alias="metformin-rosiglitazone")
    metformin_pioglitazone: str = Field(default="No", alias="metformin-pioglitazone")


# ---- routes ----
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/options")
def options():
    return {"age": AGE_ORDER, **levels}


@app.post("/predict-readmission-risk")
def predict(patient: Patient):
    try:
        # by_alias restores the hyphenated medication column names
        raw = patient.model_dump(by_alias=True)

        check_categories(raw)
        X = preprocess_patient(raw, feature_columns)

        risk_score = float(model.predict_proba(X)[0, 1])
        flag = risk_score >= TOP20_THRESHOLD
        est_prob = risk_score / (risk_score + W * (1 - risk_score))

        return {
            "risk_score": round(risk_score, 4),
            "estimated_probability": round(est_prob, 4),
            "flag_for_follow_up": flag,
            "threshold_used": round(TOP20_THRESHOLD, 4),
        }

       
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))