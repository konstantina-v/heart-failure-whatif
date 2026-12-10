# Heart failure "what-if" explorer

A small, transparent prototype of a clinical **what-if** tool, the kind of question a healthcare digital twin should answer:

> *"For this patient, how would the predicted risk change if ejection fraction were 25% instead of 38%, or creatinine 2.5 instead of 1.1, and how sure is the model?"*

A clinician changes values and sees:
1. **the risk change** (starting patient vs what-if),
2. **how sure the model is** (range across 200 re-trained models),
3. **which change moved the risk most**, and
4. **a provenance log** recording the exact data and model version behind every answer.

> ⚠️ Research and education only. Not a medical device; not for decisions about real patients.

## Why this project
Digital twins in healthcare are expected to answer counterfactual questions safely. Even this minimal version shows the issues that matter: **leakage**, **calibration**, **uncertainty**, **subgroup performance**, **extrapolation**, **traceability**, and the gap between *association* and *intervention*. The project also maps these to the **EU AI Act** high-risk requirements.

## Key results
| | |
|---|---|
| Data | UCI #519, 299 patients with severe heart failure, 96 deaths (32%) |
| Model | Logistic regression, 11 inputs, `time` excluded (leaks the outcome) |
| AUC (repeated 5-fold CV) | **0.76** (SD 0.06) |
| Brier score | **0.178** vs 0.218 for always predicting 32% |
| Strongest predictors | Ejection fraction ↓, serum creatinine ↑, age ↑ |
| Women vs men | Similar (AUC 0.78 vs 0.75) |
| By age | One cut-off misses 55% of deaths under 60 but flags most patients over 70 |

Details: [MODEL_CARD.md](MODEL_CARD.md) · [EU_AI_ACT_CHECKLIST.md](EU_AI_ACT_CHECKLIST.md) · [reports/fairness.md](reports/fairness.md)

![Calibration plot](reports/calibration.png)

## Design decisions
- **`time` is excluded.** Follow-up ends at death, so short follow-up gives away the outcome. Keeping it would raise the AUC and make the model useless at the moment a clinician asks the question.
- **An explainable model.** With 299 patients, logistic regression is about as accurate as more complex models, and every effect can be read and checked clinically.
- **Log-transformed CPK and creatinine.** Both are heavily skewed (CPK: 75% of patients ≤ 582, max 7861).
- **Accuracy is not reported.** "Always predict survival" already scores 67.9%. AUC, Brier score and calibration are reported instead.
- **Cross-validation instead of one split.** A single 80/20 split of 299 patients would give a noisy estimate.
- **Bootstrap uncertainty.** Shown for every answer, so clinicians can see when the data cannot pin a risk down.
- **Inputs bounded to the training range.** The model is never asked to extrapolate.
- **Provenance by design.** Every answer is logged with model ID, version, training time, data SHA-256 and app version (EU AI Act Art. 12).

## Run it yourself (Windows, Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python explore.py      # step 2: explore the data
python train.py        # step 3: train, evaluate, save model + metadata
python fairness.py     # step 5: performance by sex and age
streamlit run app.py   # step 4: the what-if app (opens in your browser)
```

## Project structure
```
explore.py               data exploration
features.py              shared feature list, labels, sex coding
train.py                 model training, cross-validation, bootstrap, provenance metadata
fairness.py              subgroup analysis -> reports/fairness.md
app.py                   Streamlit what-if app with provenance log
data/                    frozen copy of UCI dataset 519
models/                  trained model, metadata, out-of-fold predictions
reports/                 calibration plot, subgroup table
MODEL_CARD.md            intended use, performance, limitations
EU_AI_ACT_CHECKLIST.md   classification and Art. 9–15 self-assessment
```

## Limitations and next steps
- Single-centre cohort (Pakistan, 2015), no external validation.
- **Associational, not causal:** the app shows the risk of patients *with* a value, not the effect of *changing* it. A next step is a survival model (e.g. Cox) plus causal-inference methods, so that interventional questions can be answered properly.
- The outcome is "death during a variable follow-up period". A survival model would give risk at fixed times, such as 6 or 12 months.
- Age-specific thresholds or recalibration are needed (see subgroup results).

## Data and citation
Heart Failure Clinical Records, UCI Machine Learning Repository, dataset 519, licensed CC BY 4.0.
Ahmad T et al. *Survival analysis of heart failure patients: a case study.* PLoS ONE 2017;12(7):e0181001.
Chicco D, Jurman G. *BMC Med Inform Decis Mak* 2020;20:16.

## About
Built by a physiotherapist with an MSc in AI for Health, as preparation for PhD research on clinical what-if questions for healthcare digital twins.
