Diabetes 130 US hospitals for years 1998-2008 UCI
UCI-University of California Irvine
The dataset donated by Commonwealth University Virginia

Samples-101766
Features-50

The target column- readmitted(NO,>30,<30)
hbAIc-haemoglobin A1C-blood test that measures blood sugar level over the past 2 to 3 months

SHAP-Shapley Addictive exPlanations
example-the model takes in a patients's fetaures and outputs a readmission score 0.73,then SHAP anwers "of that 0.73 how much did each individual feature contribute?"

7-step plan:
1.Load & explore
2.Handle missing/messy values
3.Feature engineering — this is where ICD-9 grouping lives
4.Train baseline model → compare
5.SHAP
6.Business threshold framing
7.Deploy via FastAPI

Observations made on the dataset:
1.the null values are indicated by '?'.the columns that contain them are:
   race 2273
   weight 98569
   payer_code 40256
   medical_specialty 49949
   diag_1 21
   diag_2 358
   diag_3 1423
2.Age is indicated by using intervals of size 10
3.race-needed because
      in practice, race often does show a statistical association with readmission in real hospital data. Not because race causes anything biologically — but because race in the US correlates with things that do affect health outcomes: access to primary care, insurance quality, neighborhood healthcare infrastructure, historical disparities in how symptoms get taken seriously by providers, and so on. The Strack et al. paper itself kept race in as a covariate precisely because these kinds of demographic patterns showed up in their data.
4.discharge_disposition_id-Some codes in that column mean the patient died or went to hospice. A dead patient can't be "readmitted," so those rows should be excluded from dataset entirely
5.total of 71518 unique patients

proceesing data:
1.the col weight and payer code are removed
2.the columns admission_type_id,discharge_disposition_id,admission_source_id are in number and they have to be mapped with their descriptions in the file ids_mapping.csv
3.the above 3 columns are retrieved from the file and are converted to 3 individual dataframes and they have been merged with processed_data based on admission_type_id,discharge_disposition_id,admission_source_id so 3 extra columns of descriptions are added to the processed_data dataframe
4.missing values are handled: medical specialty and race are filled with unknown and the other columns have very less percentage of missing values so those rows are dropped

What ICD-9 is:
ICD stands for International Classification of Diseases. It's a standardized coding system, maintained by the WHO, where every known disease, condition, injury, or medical complaint gets assigned a specific numeric (or alphanumeric) code. It's how hospitals, insurance companies, and health records systems record "what was wrong with this patient" in a structured, consistent way — instead of doctors writing free-text notes that are impossible to analyze at scale.
"ICD-9" is the 9th revision of this system (there's now ICD-10, ICD-11 in newer use, but this dataset — collected 1999-2008 — uses ICD-9, since that was the standard at the time).
Instead of treating "code 410.21" and "code 410.9" as two totally unrelated categories, you group all codes in a related range together into a single, broader category — e.g., all 390-459 range codes become "Circulatory" (heart/blood vessel related conditions), all 460-519 become "Respiratory", etc.
It's not arbitrary — it follows genuine medical classification boundaries (each ICD-9 range does correspond to a real body-system category), so you're not losing meaningful information, just reducing 700+ overly-specific codes down to a manageable ~9-10 categories that the model can actually learn patterns from, while still preserving the medically relevant distinction (heart problem vs. digestive problem vs. injury, etc.).


Feature engineering:
1.ICD-9 diagnosis grouping:
    V codes — supplemental classification, covering things like routine checkups, follow-up care, vaccinations, family history factors — patients being coded        this way as a primary diagnosis often reflects a fundamentally different kind of hospital encounter (e.g., "here for observation/follow-up" rather than          "here because something acute is wrong")
    E codes — external causes of injury/poisoning (car accidents, falls, drug overdoses, etc.) — genuinely different clinical profile than a disease-driven          admission, and could plausibly correlate differently with readmission risk than, say, a circulatory diagnosis
2.deriving features:
   number_outpatient, number_emergency, number_inpatient
   number_outpatient — how many outpatient visits this patient had in the year before this current hospital stay (outpatient = clinic visits, doesn't involve       being admitted overnight — think routine check-ups, follow-ups)
   number_emergency — how many emergency room visits in the year before
   number_inpatient — how many times this patient was actually admitted to a hospital (inpatient = admitted overnight/multi-day stay) in the year before
   A patient with a high number in any of these three is showing a pattern — they're a "frequent flyer" in the healthcare system, which is one of the strongest     known predictors of future readmission (someone who's been to the ER 4 times and admitted twice in the past year is a fundamentally different risk profile       than someone with zero prior visits, regardless of which specific type of visit dominates).

Encoding:
1.Firstly check how many categorical columns are there 
2.age mapping
3.Feature X and Target Y defining
4.one-hot encoding
Why patient_nbr must be excluded from the model's features (X): if you left it in, a model — especially something flexible like a Random Forest — could technically start "memorizing" that certain ID numbers correlate with readmitted_30d in your training data (since a frequently-readmitted patient's ID appears multiple times, always paired with risk-relevant outcomes). That's not learning anything generalizable about what causes readmission risk — it's just memorizing specific people's IDs, which is completely useless for a new, unseen patient with a never-before-seen ID number. This is a classic case of data leakage — the model appearing to perform well by cheating, rather than actually learning transferable patterns.

Modeling:
  1.  ~97,716 rows but only 69,166 unique patients, meaning roughly 28,550 rows (about 29%) belong to patients with more than one encounter in your dataset. That's a substantial leakage risk if you use a naive random split — nearly a third of your data could have the same patient's other visits leaking across train and test.
This confirms you need a group-aware split — GroupShuffleSplit, splitting by patient_nbr so all of a given patient's encounters land entirely in either train or test, never both.
 2. What "readmit rate" means here: it's just the percentage of rows where readmitted_30d = 1 (patient was readmitted within 30 days), out of all rows in that set. Recall earlier we found this is about 10.87% across your entire dataset — roughly 11 out of every 100 patients get readmitted within 30 days, and 89 don't.

Why we're checking this separately for train and test: when you split your data into train and test sets, you want both pieces to look like "miniature versions" of your full dataset — same general characteristics, just smaller. If, by bad luck, your random split happened to put most of the high-risk patients into the training set and few into the test set, your test set would end up looking artificially "easier" or "different" than reality — and any performance numbers you get from testing on it wouldn't be trustworthy or representative.

What the actual numbers tell you:

Whole dataset: ~10.87% readmitted
Train set: 10.84% readmitted
Test set: 10.99% readmitted

  3.ROC-AUC measures how well your model separates the two classes across every possible threshold, not just one fixed cutoff. Concretely: if you randomly picked one patient who actually got readmitted and one who didn't, ROC-AUC is the probability your model would correctly assign a higher risk score to the readmitted patient. It ranges from 0.5 (no better than random guessing — a coin flip) to 1.0 (perfect separation).
0.5 → model isn't distinguishing anything, pure chance
0.7–0.8 → decent, typical for real-world tabular healthcare data (readmission is genuinely hard to predict — human factors, unmeasured variables)
0.9+ → very strong, sometimes a red flag that something's leaking information it shouldn't have access to (worth double-checking, not just celebrating)

For logistic regression:
  -accuracy:89%
  but confusion matrix reveals that "17,269 — correctly identified as "not readmitted" (true negatives)
26 — incorrectly flagged as "will be readmitted" when they weren't (false positives)
2,117 — patients who WERE actually readmitted, but the model said "not at risk" (false negatives) — this is the real problem
18 — patients who were readmitted, and the model correctly caught it (true positives)"
Out of 2,135 patients who were actually readmitted within 30 days, the model only correctly identified 18 of them. That's the recall for class 1: 0.01, or 1%. The model is essentially never predicting "high risk" — it's defaulting to "not at risk" for almost everyone, because that's the easy, low-risk-of-being-wrong strategy given the 89/11 imbalance. It achieves high accuracy by being a coward, not by being smart.
Next: try class_weight='balanced'

for random forest:
-Verdict: logistic regression is currently doing better than Random Forest for your use case. At a higher recall (0.57 vs 0.39), logistic regression is also getting slightly better precision (0.17 vs 0.19 — roughly comparable, actually). Random Forest simply isn't beating the simpler baseline here, even after all this threshold tuning. Its ROC-AUC (0.65) is also marginally lower than logistic regression's (0.664).
-Why this might be happening — a genuinely interesting, defensible insight for your project:
Random Forest's advantage is usually finding non-linear patterns and feature interactions. If it's not outperforming a simple linear model here, that's actually meaningful information: it may suggest the relationship between your features and readmission risk in this dataset is largely linear/additive rather than driven by complex interactions — or that Random Forest's default hyperparameters aren't well-tuned for this specific data yet (only just tried n_estimators=200 with defaults otherwise)
-Trained Random Forest (class_weight=balanced_subsample). ROC-AUC 0.653, worse than logistic regression (0.664). At comparable recall (~0.4-0.57), RF precision (0.19) is similar to or slightly better than LR (0.17), but LR still wins on ROC-AUC. RF not clearly outperforming a linear model — worth investigating with XGBoost next, and possibly hyperparameter tuning RF later. Next: train XGBoost with scale_pos_weight for imbalance.

for XGBoost:
   -XGBoost (tuned)  has the best ROC-AUC of everything you've tried (0.675), and slightly better recall than balanced logistic regression too (0.59 vs 0.57), at essentially the same precision (0.17). This is the current best model, and it makes sense — this is exactly what tuning max_depth, learning_rate, and subsampling is supposed to do: let XGBoost's real strength (capturing non-linear feature interactions) actually show up, instead of being drowned out by an unregularized, poorly-tuned default configuration.

SHAP - done

business threshold analysis:
Total Expected Cost(threshold) = 
    (False Positives at this threshold × cost per unnecessary intervention) 
  + (False Negatives at this threshold × cost per missed readmission)
Cost of missed readmission (false negative): $13,800
Cost of unnecessary intervention (false positive): $200 (a reasonable mid-range estimate for a phone-based follow-up program)
These cost estimates are illustrative, drawn from published national averages rather than hospital-specific data; a real deployment would use the specific hospital's actual costs."
       note:for more lower threshold values, the model flags literally the entire population,if the entire population is flagged and asked to come for a foloow-up then what is the use of a model here anyway? So, here the threshold is based on the the staff capacity and there isnt any right threshold cause the raw fact is when u flag more patients the cost of readmission reduces and the hospital wont get penalised.

    the honest conclusion isn't "here's the one right threshold" — it's that the right threshold depends entirely on how much follow-up capacity the hospital is willing to fund, and this curve is the tool that lets them make that tradeoff explicitly. A hospital that can only staff 20% capacity faces ~$19M in expected cost; if they invest in staffing to reach 40% capacity, cost drops to ~$13M — a ~$6M reduction, which they could weigh against the actual cost of hiring more care coordinators.
    "Rather than recommending a single fixed threshold, this analysis provides hospitals with a cost-vs-capacity curve, allowing administrators to select an operating point based on their actual staffing constraints and to quantify the expected financial return of expanding follow-up capacity."

Fixed critical bug: expired/hospice patients weren't fully filtered (found via SHAP anomaly). Refiltered, re-encoded, re-split, retrained. Final model: XGBoost tuned, ROC-AUC 0.668. SHAP confirms number_inpatient/total_prior_visits as dominant risk factors; A1Cresult/max_glu_serum NOT major features in this model (contrasts with original Strack et al. paper — worth discussing). Cost analysis: pure cost-minimization threshold (0.10) flags ~everyone, operationally unrealistic. Built cost-vs-capacity curve instead — no clean "optimal" point, cost declines steadily with capacity (~$26M at 5% capacity down to ~$4M at 95%). Next: FastAPI deployment.