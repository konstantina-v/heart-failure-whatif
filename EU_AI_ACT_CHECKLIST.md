# EU AI Act checklist

Regulation (EU) 2024/1689 (the "AI Act"). This is a self-assessment for a portfolio project, **not legal advice**.
Its purpose is to show what *would* be required if a tool like this were developed into a product.

## 1. Classification: where would this system sit?

| Question | Answer for this project |
|---|---|
| Is it an AI system (Art. 3(1))? | Yes. A machine-learning model that infers risk predictions from inputs. |
| Is it in scope now? | **Probably not.** It is developed solely for research and education and is not placed on the market or put into service (Art. 2(6) and 2(8) exclude scientific research and pre-market development). |
| If it became a product? | Software that predicts mortality to support clinical decisions would be a **medical device** under the MDR (Regulation (EU) 2017/745). Under MDR Rule 11 it would likely be class IIa or higher, needing a notified body. That makes it a **high-risk AI system** under Art. 6(1) and Annex I. |
| Prohibited practice (Art. 5)? | No. |
| Application dates | High-risk obligations for Annex I products apply later than the rest of the Act, and the dates have been subject to amendment proposals. **Check the current timeline before relying on any date.** |

## 2. High-risk requirements: what this demo shows vs what a product would need

Status: ✅ demonstrated here · 🟡 partly · ❌ not done (needed for a real product)

| Article | Requirement | Status | Where / what is missing |
|---|---|---|---|
| Art. 9 | Risk management system across the lifecycle | 🟡 | Risks listed in the [model card](MODEL_CARD.md) (under-estimation at low risk, age-dependent sensitivity, no external validation). No formal ISO 14971 process. |
| Art. 10 | Data governance: relevance, representativeness, bias examination | 🟡 | Data source, licence, hash and known gaps are documented. Leakage (`time`) removed. Bias examined by sex and age in `fairness.py`. Missing: representativeness for EU patients, data from more than one centre. |
| Art. 11 + Annex IV | Technical documentation | 🟡 | Model card, `model_metadata.json`, pinned `requirements.txt`, reproducible training script. Missing: full Annex IV structure, design specification, validation reports. |
| Art. 12 | Record-keeping / automatic logging | ✅ | The app logs every answer with timestamp, inputs, output, uncertainty range, model ID and version, data hash and app version (`logs/predictions.jsonl`). A product would need tamper-proof storage and a retention policy. |
| Art. 13 | Transparency and instructions for use | 🟡 | The app shows the model version, performance, uncertainty and a warning. The model card states intended use and limits. Missing: formal instructions for use written for clinicians. |
| Art. 14 | Human oversight | 🟡 | The tool only informs. It makes no decision, shows uncertainty to counter automation bias, and per-change effects let the clinician check whether the reasoning is plausible. Missing: tested oversight measures and user training. |
| Art. 15 | Accuracy, robustness, cybersecurity | 🟡 | Accuracy reported with cross-validation spread and subgroup CIs. Inputs are bounded to the training range. Missing: external validation, robustness to shifted populations, security review. |
| Art. 17 | Quality management system | ❌ | Not applicable to a portfolio project. Would be combined with the MDR QMS (ISO 13485). |
| Art. 43 | Conformity assessment | ❌ | Would go through the MDR notified body procedure. |
| Art. 72–73 | Post-market monitoring, serious-incident reporting | ❌ | Would need monitoring of calibration drift. The provenance log is the building block for that. |
| Art. 4 | AI literacy of staff | 🟡 | The README and model card explain the model's limits in plain language. |

## 3. Fundamental rights and fairness

- **Sex:** discrimination and calibration were similar for women and men (AUC 0.78 vs 0.75, overlapping CIs). The subgroup of women is small (34 deaths).
- **Age:** with one cut-off, sensitivity is 45% under 60 vs 89% at 70+. A deployed system would need age-aware thresholds or recalibration, or a documented justification.
- **Not examined (not in the data):** ethnicity, socioeconomic status, comorbidities beyond the five binary flags.

## 4. What a real digital-twin version would add
1. External validation on European cohorts, ideally multi-centre.
2. A survival or causal model, so "what if we changed X" is answered as an intervention, not an association.
3. Formal risk management (ISO 14971) and usability testing with clinicians (IEC 62366).
4. Monitoring of the model in use: calibration drift alarms built on the provenance log.
