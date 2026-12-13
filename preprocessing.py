import pandas as pd
import re
AGE_ORDER = [
    '[0-10)', '[10-20)', '[20-30)',
    '[30-40)', '[40-50)', '[50-60)',
    '[60-70)', '[70-80)', '[80-90)',
    '[90-100)'
]

AGE_MAPPING = {age: i for i, age in enumerate(AGE_ORDER)}

MED_COLUMNS = [
    'metformin', 'repaglinide', 'nateglinide',
    'chlorpropamide', 'glimepiride', 'acetohexamide',
    'glipizide', 'glyburide', 'tolbutamide',
    'pioglitazone', 'rosiglitazone', 'acarbose',
    'miglitol', 'troglitazone', 'tolazamide',
    'examide', 'citoglipton', 'insulin',
    'glyburide-metformin', 'glipizide-metformin',
    'glimepiride-pioglitazone',
    'metformin-rosiglitazone',
    'metformin-pioglitazone'
]


def map_icd9_to_category(code):
    if pd.isna(code):
        return 'Missing'

    code = str(code)

    if code.startswith('V'):
        return 'Supplemental_V'
    if code.startswith('E'):
        return 'External_Injury_E'

    try:
        code_num = float(code)
    except ValueError:
        return 'Other'

    if 250 <= code_num < 251:
        return 'Diabetes'
    if (390 <= code_num <= 459) or code_num == 785:
        return 'Circulatory'
    if (460 <= code_num <= 519) or code_num == 786:
        return 'Respiratory'
    if (520 <= code_num <= 579) or code_num == 787:
        return 'Digestive'
    if 800 <= code_num <= 999:
        return 'Injury'
    if 710 <= code_num <= 739:
        return 'Musculoskeletal'
    if (580 <= code_num <= 629) or code_num == 788:
        return 'Genitourinary'
    if 140 <= code_num <= 239:
        return 'Neoplasms'
    if 1 <= code_num <= 139:
        return 'Infectious'
    # Explicitly exclude diabetes range (250-251) from Endocrine_Metabolic
    if (240 <= code_num <= 279) and not (250 <= code_num < 251):
        return 'Endocrine_Metabolic'
    if 280 <= code_num <= 289:
        return 'Blood'
    if 290 <= code_num <= 319:
        return 'Mental'
    if 320 <= code_num <= 389:
        return 'Nervous_System'
    if 680 <= code_num <= 709:
        return 'Skin'
    if 780 <= code_num <= 799:
        return 'Symptoms_IllDefined'
    if 640 <= code_num <= 679:
        return 'Pregnancy'

    return 'Other'

def _key(name: str) -> str:
    """Whitespace-insensitive key: ' Emergency Room' and 'Emergency Room' match."""
    return re.sub(r"\s+", "", str(name))


def preprocess_patient(data: dict, feature_columns: list) -> pd.DataFrame:
    """
    Turn one raw patient dict into a single-row DataFrame whose columns
    match the 239-column training matrix exactly (names and order).
    
    """
    
    d = data.copy()
    for m in MED_COLUMNS:          # unspecified medications mean "not prescribed"
        d.setdefault(m, 'No')
    # 1. Age band -> ordinal integer
    age_val = d.get('age')
    if age_val not in AGE_MAPPING:
        raise ValueError(f"Invalid age band: {age_val!r}. Must be one of {AGE_ORDER}")
    d['age'] = AGE_MAPPING[age_val]

    # 2. Diagnosis codes -> clinical categories
    for col in ['diag_1', 'diag_2', 'diag_3']:
        d[f'{col}_category'] = map_icd9_to_category(d.pop(col))

    # 3. Derived features (same formulas as the notebook)
    d['total_prior_visits'] = (
        d['number_outpatient'] + d['number_emergency'] + d['number_inpatient']
    )
    d['had_prior_inpatient'] = int(d['number_inpatient'] > 0)
    d['num_med_changes'] = sum(d.get(m, 'No') in ('Up', 'Down') for m in MED_COLUMNS)
    d['num_meds_prescribed'] = sum(d.get(m, 'No') != 'No' for m in MED_COLUMNS)

    # 4. One row, then one-hot encode every text column.
    #    No drop_first: reindexing below discards the baseline columns,
    #    which reproduces what drop_first did during training.
    df = pd.DataFrame([d])
    text_cols = df.select_dtypes(exclude=['number', 'bool']).columns.tolist()
    df = pd.get_dummies(df, columns=text_cols)

    # 5. Rename dummies to the exact training names, ignoring whitespace
    #    differences, then align to the training column order.
    lookup = {_key(c): c for c in feature_columns}
    df.columns = [lookup.get(_key(c), c) for c in df.columns]
    df = df.reindex(columns=feature_columns, fill_value=0)

    return df.astype(float)