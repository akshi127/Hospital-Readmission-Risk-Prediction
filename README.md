# 30-Day Hospital Readmission Risk Prediction

An end-to-end pipeline that scores diabetic inpatients by their risk of readmission within 30 days, with a FastAPI service and a small web interface. Built on the UCI "Diabetes 130-US hospitals (1999-2008)" dataset.

## What it does

- Cleans and engineers features from ~100K real hospital encounters.
- Trains and compares Logistic Regression, Random Forest and XGBoost.
- Explains the model with SHAP.
- Turns the score into a follow-up decision using a cost-vs-capacity analysis.
- Serves predictions through `POST /predict-readmission-risk` and a browser form.

## Results

| Model | ROC-AUC (held-out patients) |
|---|---|
| Logistic Regression (class-weighted) | 0.6593402618805928 |
| Random Forest (class-weighted) | 0.6513642631691428 |
| **XGBoost (tuned, scale_pos_weight)** | **0.669** |

- Only about 11% of encounters are readmitted within 30 days, so accuracy is not used. Models are judged on ROC-AUC, precision and recall.
- Readmission is hard to predict from these fields: a ROC-AUC near 0.67 matches what other work on this dataset reports.
- **Calibration:** XGBoost scores are inflated by class weighting. Correcting them gives a mean predicted rate of 10.6% against an actual 11.3% on held-out patients (Brier score 0.096).

## Key decisions

- **Target:** readmitted within 30 days vs. everything else (the outcome Medicare penalizes hospitals for).
- **Leakage control:** the train/test split is grouped by patient, so no patient appears on both sides.
- **Rows removed:** patients who died or went to hospice are excluded, since they cannot be readmitted.
- **Diagnosis codes:** ~700 ICD-9 codes are grouped into 18 clinical categories.
- **Missing values:** `?` is converted to an explicit "Unknown" category. "None" in the lab-test columns means *test not performed* and is kept as a category.
- **Bug caught along the way:** an earlier pipeline silently turned that "None" into blanks, which hid the HbA1c signal. Retraining after the fix and checking the API against the training matrix (500 of 500 sampled patients matched exactly) is why the serving code can be trusted.

## What drives risk (SHAP)

- Prior inpatient stays are the strongest driver by a wide margin, followed by discharge destination and total prior visits.
- Whether HbA1c was measured ranks 17th of 241 features. Patients with a measurement had lower model-predicted risk (about 10% lower odds on average), the same direction reported by Strack et al. (2014). The effect is modest and associational, not causal.
![alt text](image.png)

## From score to decision

A pure cost-minimizing threshold flags nearly every patient, which no hospital could staff. The analysis instead plots expected cost against follow-up capacity (`outputs/cost_vs_capacity.png`), so a hospital can choose how many patients it can follow up and see the cost of that choice. The API flags the top 20% by risk.
![alt text](image-1.png)

Cost assumptions are illustrative: about $13,800 per readmission (national totals divided by readmission count) and $200 per follow-up contact. A real deployment would use the hospital's own figures.


## Run it

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000/ for the form, or http://127.0.0.1:8000/docs for the API.

Example request body: see `test_preprocessing.py` for a complete patient. The response contains `risk_score`, `estimated_probability`, `flag_for_follow_up` and `threshold_used`.

## Project layout

```
main.py                API and routes
preprocessing.py       raw patient -> model features (mirrors training)
static/index.html      web form
models/                trained model, feature list, thresholds, valid categories
notebooks/             exploration, cleaning, modeling, SHAP, cost analysis
outputs/               plots
test_preprocessing.py  unit checks
verify_preprocessing.py  compares API preprocessing with the training matrix
```

To rebuild the data, download the dataset from the UCI repository (Diabetes 130-US hospitals for years 1999-2008) into `data/` and run the notebooks in order.

## Limitations

- Data covers US hospitals from 1999 to 2008 and diabetic patients only.
- Model discrimination is modest; use it to prioritize follow-up, not to decide care.
- SHAP shows what the model relies on, not what causes readmission.
- Diagnosis codes entered in the form are not validated.
- Educational project, not a clinical tool.
