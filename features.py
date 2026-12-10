"""Shared definitions: which columns the model uses and how to show them to clinicians.

Kept in one place so training, fairness checks and the app can never disagree.
"""

TARGET = "death_event"

# "time" (follow-up days) is deliberately excluded: follow-up ends at death,
# so a short time partly reveals the outcome (target leakage).
LEAKY_COLUMNS = ["time"]

# Heavily right-skewed lab values: modelled on a log scale.
LOG_FEATURES = ["creatinine_phosphokinase", "serum_creatinine"]
OTHER_FEATURES = [
    "age",
    "ejection_fraction",
    "serum_sodium",
    "platelets",
    "anaemia",
    "diabetes",
    "high_blood_pressure",
    "sex",
    "smoking",
]
FEATURES = LOG_FEATURES + OTHER_FEATURES

BINARY_FEATURES = ["anaemia", "diabetes", "high_blood_pressure", "sex", "smoking"]

# Clinician-facing labels, units and slider step sizes.
LABELS = {
    "age": ("Age", "years", 1),
    "ejection_fraction": ("Ejection fraction", "%", 1),
    "serum_creatinine": ("Serum creatinine", "mg/dL", 0.1),
    "serum_sodium": ("Serum sodium", "mmol/L", 1),
    "creatinine_phosphokinase": ("Creatine phosphokinase (CPK)", "mcg/L", 10),
    "platelets": ("Platelets", "per µL", 1000),
    "anaemia": ("Anaemia", "", None),
    "diabetes": ("Diabetes", "", None),
    "high_blood_pressure": ("High blood pressure", "", None),
    "sex": ("Sex", "", None),
    "smoking": ("Smoking", "", None),
}

# Coding from the original study (Ahmad et al., 2017): sex 1 = man, 0 = woman.
SEX_NAMES = {0: "Woman", 1: "Man"}
