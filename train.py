"""Step 3: train a simple, explainable risk model for death during follow-up.

Run:  python train.py

Produces
  data/heart_failure_uci519.csv   frozen copy of the dataset (so results are reproducible)
  models/model.joblib             final model + 200 bootstrap models (for uncertainty)
  models/model_metadata.json      provenance: data hash, versions, metrics, coefficients
  models/oof_predictions.csv      out-of-fold predictions (used by fairness.py)
  reports/calibration.png         predicted vs observed risk
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from features import FEATURES, LEAKY_COLUMNS, LOG_FEATURES, OTHER_FEATURES, TARGET

SEED = 42
N_BOOTSTRAP = 200
MODEL_VERSION = "1.0.0"

ROOT = Path(__file__).parent
DATA_FILE = ROOT / "data" / "heart_failure_uci519.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data() -> pd.DataFrame:
    """Download UCI dataset 519 once, then always use the frozen local copy."""
    if not DATA_FILE.exists():
        from ucimlrepo import fetch_ucirepo

        heart = fetch_ucirepo(id=519)
        df = pd.concat([heart.data.features, heart.data.targets], axis=1)
        DATA_FILE.parent.mkdir(exist_ok=True)
        df.to_csv(DATA_FILE, index=False)
        print(f"Downloaded and saved {DATA_FILE.name}")
    return pd.read_csv(DATA_FILE)


def build_pipeline() -> Pipeline:
    """Log-transform skewed labs, standardise everything, then logistic regression.

    Standardising puts every coefficient on the same scale ("per 1 standard
    deviation"), so their sizes can be compared directly.
    """
    preprocess = ColumnTransformer(
        [
            ("log", Pipeline([("log", FunctionTransformer(np.log, feature_names_out="one-to-one")), ("scale", StandardScaler())]), LOG_FEATURES),
            ("num", StandardScaler(), OTHER_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    model = LogisticRegression(alpha=1.0, max_iter=1000)  # mild L2 shrinkage (alpha = 1/C): small dataset
    return Pipeline([("preprocess", preprocess), ("model", model)])


def plot_calibration(y: pd.Series, p: np.ndarray, path: Path) -> None:
    """Group patients into 5 risk bands and compare predicted vs observed death rate."""
    bands = pd.qcut(p, q=5, labels=False, duplicates="drop")
    table = pd.DataFrame({"pred": p, "obs": y.to_numpy(), "band": bands}).groupby("band").mean()

    ink, ink2, grid, base, blue = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
    fig, ax = plt.subplots(figsize=(4, 3), dpi=200)
    ax.plot([0, 1], [0, 1], color=base, linewidth=1, linestyle="--", zorder=1)
    ax.text(0.97, 0.90, "perfect", color=ink2, fontsize=7, ha="right", rotation=36)
    ax.plot(table["pred"], table["obs"], color=blue, linewidth=2, marker="o", markersize=5, zorder=2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted risk (mean per fifth)", color=ink2, fontsize=8)
    ax.set_ylabel("Observed death rate", color=ink2, fontsize=8)
    ax.set_title("Predicted vs observed risk, 5 risk fifths", color=ink, fontsize=9, loc="left")
    ax.text(0, -0.30, "Out-of-fold predictions, n = 299 (about 60 patients per point)",
            transform=ax.transAxes, color=ink2, fontsize=6.5)
    ax.grid(color=grid, linewidth=0.6)
    ax.tick_params(colors=ink2, labelsize=7, length=0)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(base)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]
    print(f"Data: {len(df)} patients, {y.sum()} deaths. Excluded (leakage): {LEAKY_COLUMNS}")

    pipe = build_pipeline()

    # --- 1. How well does it work on patients it has NOT seen? ---------------
    # With only 299 patients a single train/test split is noisy, so we use
    # 5-fold cross-validation repeated 10 times and report mean and spread.
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    scores = cross_validate(pipe, X, y, cv=cv, scoring=["roc_auc", "neg_brier_score"])
    auc = scores["test_roc_auc"]
    brier = -scores["test_neg_brier_score"]
    prevalence = y.mean()
    print(f"AUC   {auc.mean():.3f} (SD {auc.std():.3f})   [0.5 = coin flip]")
    print(f"Brier {brier.mean():.3f} (SD {brier.std():.3f})   [{prevalence * (1 - prevalence):.3f} = always predict {prevalence:.0%}]")

    # Out-of-fold predictions: every patient gets a prediction from a model
    # that never saw them. Used for calibration and the fairness checks.
    oof = cross_val_predict(
        pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba"
    )[:, 1]
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    pd.DataFrame({"row": df.index, "risk_oof": oof}).to_csv(MODEL_DIR / "oof_predictions.csv", index=False)
    plot_calibration(y, oof, REPORT_DIR / "calibration.png")
    print(f"Out-of-fold AUC {roc_auc_score(y, oof):.3f}, Brier {brier_score_loss(y, oof):.3f}")

    # --- 2. Final model on all data ------------------------------------------
    final = clone(pipe).fit(X, y)

    # --- 3. Bootstrap models: how sure is the model? -------------------------
    # Refit on 200 resampled versions of the data. If they disagree a lot for a
    # patient, the data cannot pin that patient's risk down well.
    rng = np.random.default_rng(SEED)
    boot_models = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(df), len(df))
        boot_models.append(clone(pipe).fit(X.iloc[idx], y.iloc[idx]))

    names = list(final.named_steps["preprocess"].get_feature_names_out())
    coefs = final.named_steps["model"].coef_[0]
    boot_coefs = np.array([m.named_steps["model"].coef_[0] for m in boot_models])
    lo, hi = np.percentile(boot_coefs, [2.5, 97.5], axis=0)
    coef_table = pd.DataFrame(
        {"coefficient": coefs, "odds_ratio_per_SD": np.exp(coefs), "OR_95CI_low": np.exp(lo), "OR_95CI_high": np.exp(hi)},
        index=names,
    ).sort_values("coefficient", key=abs, ascending=False)
    print("\nOdds ratio per 1 SD increase (log scale for CPK and creatinine), 95% bootstrap CI:")
    print(coef_table.round(2).to_string())

    # --- 4. Save the model and its provenance ---------------------------------
    model_file = MODEL_DIR / "model.joblib"
    joblib.dump({"final": final, "bootstrap": boot_models}, model_file)

    metadata = {
        "model_version": MODEL_VERSION,
        "model_id": sha256_of(model_file)[:12],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algorithm": "Logistic regression (L2, alpha=1.0), log-transformed CPK and creatinine, standardised inputs",
        "data_source": "UCI Machine Learning Repository, dataset 519 (Heart Failure Clinical Records), CC BY 4.0",
        "data_file": DATA_FILE.name,
        "data_sha256": sha256_of(DATA_FILE),
        "n_patients": int(len(df)),
        "n_deaths": int(y.sum()),
        "features": FEATURES,
        "excluded_features": {"time": "follow-up length; ends at death, so it leaks the outcome"},
        "feature_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in FEATURES},
        "reference_patient_medians": {c: float(df[c].median()) for c in FEATURES},
        "metrics_repeated_cv": {
            "auc_mean": round(float(auc.mean()), 3),
            "auc_sd": round(float(auc.std()), 3),
            "brier_mean": round(float(brier.mean()), 3),
            "brier_sd": round(float(brier.std()), 3),
            "brier_always_predict_prevalence": round(float(prevalence * (1 - prevalence)), 3),
            "scheme": "5-fold stratified CV x 10 repeats",
        },
        "coefficients": {k: round(float(v), 4) for k, v in zip(names, coefs)},
        "n_bootstrap_models": N_BOOTSTRAP,
        "random_seed": SEED,
        "software": {"python_sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved model {metadata['model_id']} (version {MODEL_VERSION})")


if __name__ == "__main__":
    main()
