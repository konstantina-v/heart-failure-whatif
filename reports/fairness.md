# Subgroup performance

Out-of-fold predictions from 5-fold cross-validation (each patient scored by a model that did not see them).
Sensitivity/specificity use an illustrative cut-off of 30% predicted risk; this is not a clinical threshold.
Sex coding follows the original study: 1 = man, 0 = woman.

| Group        |   Patients |   Deaths | Observed death rate   | Mean predicted risk   | AUC (95% CI)     | Sensitivity @ 30%   | Specificity @ 30%   |
|:-------------|-----------:|---------:|:----------------------|:----------------------|:-----------------|:--------------------|:--------------------|
| All patients |        299 |       96 | 32%                   | 32%                   | 0.76 (0.70-0.82) | 70%                 | 70%                 |
| Sex: Woman   |        105 |       34 | 32%                   | 32%                   | 0.78 (0.68-0.87) | 74%                 | 69%                 |
| Sex: Man     |        194 |       62 | 32%                   | 32%                   | 0.75 (0.67-0.82) | 68%                 | 70%                 |
| Age: 40-59   |        129 |       31 | 24%                   | 20%                   | 0.78 (0.67-0.86) | 45%                 | 89%                 |
| Age: 60-69   |         93 |       27 | 29%                   | 35%                   | 0.69 (0.56-0.82) | 70%                 | 61%                 |
| Age: 70+     |         77 |       38 | 49%                   | 48%                   | 0.75 (0.64-0.85) | 89%                 | 38%                 |

**Read with care:** subgroups contain 30-60 deaths at most, so the confidence intervals are wide and overlap.
Overlapping intervals mean we cannot show a difference, not that there is none.