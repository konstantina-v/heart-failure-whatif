"""Step 4: a clinical "what-if" explorer.

Run:  streamlit run app.py

A clinician picks a starting patient, changes values (e.g. ejection fraction,
creatinine) and sees (1) how the predicted risk changes, (2) how sure the model
is, (3) which change moved the risk most, and (4) a provenance log recording
which data and model produced every answer.

Research demo only. Not a medical device. Not for clinical decisions.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import BINARY_FEATURES, FEATURES, LABELS, SEX_NAMES

APP_VERSION = "1.0.0"
ROOT = Path(__file__).parent
LOG_FILE = ROOT / "logs" / "predictions.jsonl"
TYPICAL = "Typical patient (dataset medians)"

# Diverging pair from the reference chart palette: red = raises risk, blue = lowers it.
RAISES, LOWERS = "#ec4647", "#257de0"

st.set_page_config(page_title="Heart failure what-if explorer", layout="wide")


# ---------------------------------------------------------------- loading ----
@st.cache_resource
def load_model():
    bundle = joblib.load(ROOT / "models" / "model.joblib")
    meta = json.loads((ROOT / "models" / "model_metadata.json").read_text())
    return bundle["final"], bundle["bootstrap"], meta


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "heart_failure_uci519.csv")


final_model, boot_models, meta = load_model()
data = load_data()
ranges = meta["feature_ranges"]


def clean(feature: str, value: float):
    """Give each input the type its widget expects (ints for most, 0.1 steps for creatinine)."""
    if feature == "serum_creatinine":
        return round(float(value), 1)
    return int(round(value))


def starting_values(choice: str) -> dict:
    if choice == TYPICAL:
        source = meta["reference_patient_medians"]
    else:
        source = data.loc[int(choice.split("#")[1]) - 1, FEATURES].to_dict()
    return {f: clean(f, source[f]) for f in FEATURES}


# --------------------------------------------------------------- predicting --
def predict(values: dict) -> tuple[float, float, float]:
    """Point risk from the final model + 90% range from 200 bootstrap models."""
    row = pd.DataFrame([values])[FEATURES]
    risk = final_model.predict_proba(row)[0, 1]
    boot = np.array([m.predict_proba(row)[0, 1] for m in boot_models])
    lo, hi = np.percentile(boot, [5, 95])
    return float(risk), float(lo), float(hi)


def certainty_label(lo: float, hi: float) -> str:
    width = (hi - lo) * 100
    if width < 15:
        return f"Fairly sure: the plausible range is {width:.0f} percentage points wide."
    if width < 30:
        return f"Moderately sure: the plausible range is {width:.0f} percentage points wide."
    return f"Unsure: the plausible range is {width:.0f} percentage points wide. Few similar patients in the data."


def fmt(feature: str, value) -> str:
    if feature == "sex":
        return SEX_NAMES[int(value)]
    if feature in BINARY_FEATURES:
        return "Yes" if value else "No"
    unit = LABELS[feature][1]
    shown = f"{value:,.1f}" if feature == "serum_creatinine" else f"{int(value):,}"
    return f"{shown} {unit}".strip()


# ------------------------------------------------------------------ logging --
def log_answer(entry: dict) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def read_log(n: int = 15) -> pd.DataFrame:
    if not LOG_FILE.exists():
        return pd.DataFrame()
    lines = LOG_FILE.read_text(encoding="utf-8").strip().splitlines()[-n:]
    return pd.DataFrame([json.loads(line) for line in reversed(lines)])


# ======================================================================= UI ==
st.title("Heart failure what-if explorer")
st.warning(
    "Research demonstration only. This is not a medical device and must not be used "
    "for decisions about real patients.",
    icon="⚠️",
)

# --- starting patient -------------------------------------------------------
with st.sidebar:
    st.header("1. Starting patient")
    options = [TYPICAL] + [f"Dataset patient #{i + 1}" for i in range(len(data))]

    def reset_sliders():
        for f, v in starting_values(st.session_state["start"]).items():
            # toggles need True/False; everything else keeps its number
            st.session_state[f"w_{f}"] = bool(v) if f in BINARY_FEATURES and f != "sex" else v

    choice = st.selectbox("Start from", options, key="start", on_change=reset_sliders)
    base = starting_values(choice)
    if "w_age" not in st.session_state:
        reset_sliders()
    st.button("Reset what-if values", on_click=reset_sliders)

    st.header("Model")
    st.caption(
        f"Model **{meta['model_id']}** v{meta['model_version']}, trained {meta['trained_at_utc'][:10]}  \n"
        f"{meta['algorithm']}  \n"
        f"Cross-validated AUC {meta['metrics_repeated_cv']['auc_mean']} "
        f"(SD {meta['metrics_repeated_cv']['auc_sd']})  \n"
        f"Data: {meta['data_source']}, {meta['n_patients']} patients"
    )

# --- what-if inputs ---------------------------------------------------------
left, right = st.columns([1, 1.3], gap="large")
with left:
    st.subheader("2. Change values")
    st.caption("Sliders stop at the lowest and highest values seen in the training data, so the model is never asked to guess outside its experience.")
    whatif = {}
    for f in ["ejection_fraction", "serum_creatinine", "serum_sodium", "age", "creatinine_phosphokinase", "platelets"]:
        label, unit, step = LABELS[f]
        lo, hi = ranges[f]
        whatif[f] = st.slider(
            f"{label} ({unit})", min_value=clean(f, lo), max_value=clean(f, hi),
            step=step, key=f"w_{f}", help=f"Starting value: {fmt(f, base[f])}",
        )
    cols = st.columns(2)
    for i, f in enumerate(BINARY_FEATURES):
        with cols[i % 2]:
            if f == "sex":
                whatif[f] = st.selectbox("Sex", [0, 1], format_func=SEX_NAMES.get, key=f"w_{f}")
            else:
                whatif[f] = int(st.toggle(LABELS[f][0], key=f"w_{f}"))

# --- results ----------------------------------------------------------------
base_risk, base_lo, base_hi = predict(base)
new_risk, new_lo, new_hi = predict(whatif)
changed = [f for f in FEATURES if whatif[f] != base[f]]

with right:
    st.subheader("3. Predicted risk of death during follow-up")
    m1, m2 = st.columns(2)
    m1.metric("Starting patient", f"{base_risk:.0%}")
    m2.metric("What-if", f"{new_risk:.0%}", delta=f"{(new_risk - base_risk) * 100:+.0f} percentage points",
              delta_color="inverse")
    st.markdown(f"**How sure is the model?** 90% of 200 re-trained versions of the model put the what-if risk "
                f"between **{new_lo:.0%} and {new_hi:.0%}**.  \n{certainty_label(new_lo, new_hi)}")
    st.caption("This range reflects how much the answer depends on which patients happened to be in the data. "
               "It does not cover everything that could be wrong, for example patients unlike this 2015 Pakistani cohort.")

    st.subheader("4. What moved the risk?")
    if not changed:
        st.info("Change a value on the left to see its effect.")
    else:
        rows = []
        for f in changed:
            single = dict(base, **{f: whatif[f]})
            effect = (predict(single)[0] - base_risk) * 100
            rows.append({
                "Change": f"{LABELS[f][0]}: {fmt(f, base[f])} → {fmt(f, whatif[f])}",
                "Effect": round(effect, 1),
                "Direction": "Raises risk" if effect > 0 else "Lowers risk",
                "Label": f"{effect:+.1f}",
            })
        effects = pd.DataFrame(rows).sort_values("Effect", key=abs, ascending=False)
        y_enc = alt.Y("Change:N", sort=None, title=None, axis=alt.Axis(labelLimit=320, labelColor="#191919"))
        bars = alt.Chart(effects).mark_bar(cornerRadiusEnd=4, height=18).encode(
            x=alt.X("Effect:Q", title="Change in risk if only this value changed (percentage points)",
                    axis=alt.Axis(titleColor="#666666", labelColor="#666666", gridColor="#e7e7e7")),
            y=y_enc,
            color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[RAISES, LOWERS]),
                            legend=alt.Legend(orient="top", title=None, labelColor="#666666")),
            tooltip=[alt.Tooltip("Change:N"), alt.Tooltip("Effect:Q", title="Percentage points", format="+.1f")],
        )
        labels = alt.Chart(effects).mark_text(align="left", dx=4, color="#191919").encode(
            x="Effect:Q", y=y_enc, text="Label:N"
        ).transform_filter("datum.Effect >= 0")
        labels_neg = alt.Chart(effects).mark_text(align="right", dx=-4, color="#191919").encode(
            x="Effect:Q", y=y_enc, text="Label:N"
        ).transform_filter("datum.Effect < 0")
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#c2c2c2").encode(x="x:Q")
        st.altair_chart((bars + zero + labels + labels_neg).properties(height=40 * len(effects) + 40),
                        width="stretch")
        if len(changed) > 1:
            st.caption("Each bar changes one value at a time from the starting patient. "
                       "Effects interact, so the bars need not add up to the total change.")
        st.dataframe(effects[["Change", "Effect"]].rename(columns={"Effect": "Percentage points"}),
                     hide_index=True, width="stretch")

# --- provenance log -----------------------------------------------------------
entry_key = json.dumps({"start": choice, **whatif}, sort_keys=True)
if st.session_state.get("last_logged") != entry_key:
    log_answer({
        "query_id": uuid.uuid4().hex[:8],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "starting_patient": choice,
        "inputs": whatif,
        "changed": changed,
        "risk": round(new_risk, 4),
        "range_90": [round(new_lo, 4), round(new_hi, 4)],
        "model_id": meta["model_id"],
        "model_version": meta["model_version"],
        "model_trained_utc": meta["trained_at_utc"],
        "data_source": "UCI 519",
        "data_sha256": meta["data_sha256"][:12],
        "app_version": APP_VERSION,
    })
    st.session_state["last_logged"] = entry_key

st.divider()
st.subheader("5. Provenance log")
st.caption("Every answer is recorded with the exact model and data version that produced it, "
           "so any result can be traced and reproduced later.")
log = read_log()
if not log.empty:
    shown = log[["timestamp_utc", "query_id", "starting_patient", "changed", "risk", "range_90",
                 "model_id", "model_version", "data_sha256", "app_version"]].copy()
    shown["risk"] = (shown["risk"] * 100).round(1).astype(str) + "%"
    shown["range_90"] = shown["range_90"].apply(lambda r: f"{r[0]:.0%}–{r[1]:.0%}")
    shown["changed"] = shown["changed"].apply(lambda c: ", ".join(c) if c else "none")
    st.dataframe(shown, hide_index=True, width="stretch")
    st.download_button("Download full log (JSON lines)", LOG_FILE.read_bytes(), "predictions.jsonl")
