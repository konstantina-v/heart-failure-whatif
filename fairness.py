"""Step 5: does the model work equally well for women and men, and across ages?

Run after train.py:  python fairness.py
Writes reports/fairness.md

Uses out-of-fold predictions, so every patient is scored by a model that never
saw them. Subgroups are small, so every AUC comes with a 95% bootstrap interval.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features import SEX_NAMES, TARGET

ROOT = Path(__file__).parent
THRESHOLD = 0.30  # illustrative "flag as high risk" cut-off, close to the 32% base rate
N_BOOT = 1000
SEED = 42


def auc_with_ci(y: np.ndarray, p: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    auc = roc_auc_score(y, p)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():  # need both outcomes in the resample
            boots.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, lo, hi


def summarise(name: str, group: pd.DataFrame, rng: np.random.Generator) -> dict:
    y = group[TARGET].to_numpy()
    p = group["risk_oof"].to_numpy()
    flagged = p >= THRESHOLD
    auc, lo, hi = auc_with_ci(y, p, rng)
    return {
        "Group": name,
        "Patients": len(group),
        "Deaths": int(y.sum()),
        "Observed death rate": f"{y.mean():.0%}",
        "Mean predicted risk": f"{p.mean():.0%}",
        "AUC (95% CI)": f"{auc:.2f} ({lo:.2f}-{hi:.2f})",
        f"Sensitivity @ {THRESHOLD:.0%}": f"{flagged[y == 1].mean():.0%}",
        f"Specificity @ {THRESHOLD:.0%}": f"{(~flagged[y == 0]).mean():.0%}",
    }


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "heart_failure_uci519.csv")
    oof = pd.read_csv(ROOT / "models" / "oof_predictions.csv")
    df["risk_oof"] = oof["risk_oof"].to_numpy()
    df["age_band"] = pd.cut(df["age"], bins=[0, 59, 69, 200], labels=["40-59", "60-69", "70+"])

    rng = np.random.default_rng(SEED)
    rows = [summarise("All patients", df, rng)]
    for code, label in SEX_NAMES.items():
        rows.append(summarise(f"Sex: {label}", df[df["sex"] == code], rng))
    for band in df["age_band"].cat.categories:
        rows.append(summarise(f"Age: {band}", df[df["age_band"] == band], rng))

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    md = [
        "# Subgroup performance",
        "",
        "Out-of-fold predictions from 5-fold cross-validation (each patient scored by a model that did not see them).",
        f"Sensitivity/specificity use an illustrative cut-off of {THRESHOLD:.0%} predicted risk; this is not a clinical threshold.",
        "Sex coding follows the original study: 1 = man, 0 = woman.",
        "",
        table.to_markdown(index=False),
        "",
        "**Read with care:** subgroups contain 30-60 deaths at most, so the confidence intervals are wide and overlap.",
        "Overlapping intervals mean we cannot show a difference, not that there is none.",
    ]
    (ROOT / "reports" / "fairness.md").write_text("\n".join(md), encoding="utf-8")
    print("\nSaved reports/fairness.md")


if __name__ == "__main__":
    main()
