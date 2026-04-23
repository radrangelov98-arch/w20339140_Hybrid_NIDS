# =====================================================================
#  FYP NIDS - Streamlit Application
#  Author: Radoslav Rangelov (w20339140)
#  Design: Hybrid signature + anomaly detection with noisy-OR fusion,
#          per-attack evaluation, live hardware benchmarks, CSV schema
#          validation, and per-row alert rationale.
# =====================================================================

from __future__ import annotations

import gc
import json
import os
import platform
import time
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    confusion_matrix,
    roc_curve,
)

# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------
# Default folder where the pre-trained models (Random Forest, Decision Tree) 
# and feature data are stored after being exported from the Jupyter Notebook.
ARTIFACT_DIR_DEFAULT = "artifacts"

# Identifier columns such as IPs and timestamps. We remove these before feeding 
# data into the machine learning model to prevent the model from memorising 
# specific IP addresses instead of learning actual attack behaviours.
ID_COLUMNS_LIKELY = [
    "flow_id", "destination_ip", "timestamp",
    "dst_ip", "src_address", "dst_address",
]

# Baseline confidence scores for our signature rules.
# We use a noisy-OR fusion technique. If a known attack (like a PortScan) 
# triggers a signature rule, it will automatically surpass the default threshold (0.84), 
# ensuring it gets flagged even if the anomaly detector is unsure. 
# This was specifically calibrated to address feedback regarding a true hybrid effect.
RULE_CONFIDENCES_DEFAULT = {
    "portscan": 0.90,
    "dos":      0.88,
    "brute":    0.88,
}

# Configures the Streamlit web dashboard interface.
st.set_page_config(
    page_title="SMB Hybrid Intrusion Detection System",
    layout="wide",
)

# ---------------------------------------------------------------------
# 2. Utility helpers
# ---------------------------------------------------------------------
def canon_name(name: str) -> str:
    """Standardises column names by making them lowercase and removing spaces/special characters."""
    s = str(name).strip().lower()
    s = pd.Series([s]).str.replace(r"\s+", "_", regex=True).str.replace(r"[^\w_]+", "", regex=True).iloc[0]
    return s

def canonicalise_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Applies the standardisation function to all columns in a dataset."""
    df = df.copy()
    df.columns = [canon_name(c) for c in df.columns]
    return df

def canonicalise_feature_list(features: List[str]) -> List[str]:
    """Ensures our expected feature list matches the standardised format."""
    return [canon_name(f) for f in features]

def safe_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the data by converting everything to numbers. 
    It replaces infinite values with NaN and fills missing data with the median.
    This prevents the machine learning models from crashing when encountering dirty data.
    """
    df = df.copy()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(df.median(numeric_only=True))
    return df.select_dtypes(include=[np.number]).copy()

def drop_identifier_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes the identifier columns defined earlier.
    Note: Source IPs are kept temporarily as they are needed for the signature rules.
    """
    present = [c for c in ID_COLUMNS_LIKELY if c in df.columns]
    out = df.drop(columns=present, errors="ignore") if present else df.copy()
    return out

def load_demo_csv(folder: str) -> pd.DataFrame:
    """Loads a sample dataset so the system can be tested without manual uploads."""
    for name in ["demo_full.csv", "demo_traffic_anonymised.csv"]:
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return pd.read_csv(path)
    raise FileNotFoundError(
        f"No demo CSV found in '{folder}'. Expected demo_full.csv or demo_traffic_anonymised.csv."
    )

# ---------------------------------------------------------------------
# 3. Signature rules
# ---------------------------------------------------------------------
def rule_portscan(df_raw: pd.DataFrame, unique_port_threshold: int = 20) -> pd.Series:
    """
    Signature rule to detect PortScans.
    Mode 1: Flags a source IP if it tries to connect to many different unique ports.
    Mode 2: A fallback that looks at packet sizes and flags to catch quick, tiny scans.
    """
    flag_ip = pd.Series(False, index=df_raw.index)
    flag_feat = pd.Series(False, index=df_raw.index)

    # --- Mode 1: IP-based grouping ---
    src_col = "source_ip" if "source_ip" in df_raw.columns else ("src_ip" if "src_ip" in df_raw.columns else None)
    if src_col is not None and "destination_port" in df_raw.columns:
        grp = df_raw.groupby(src_col)["destination_port"].nunique()
        suspicious = set(grp[grp >= unique_port_threshold].index)
        flag_ip = df_raw[src_col].isin(suspicious)

    # --- Mode 2: feature-based fallback ---
    feat_need = [
        "flow_duration",
        "total_fwd_packets",
        "total_backward_packets",
        "total_length_of_fwd_packets",
        "total_length_of_bwd_packets",
        "ack_flag_count",
        "psh_flag_count",
        "min_packet_length",
        "max_packet_length",
    ]
    if all(c in df_raw.columns for c in feat_need):
        flow_duration = pd.to_numeric(df_raw["flow_duration"], errors="coerce")
        total_fwd_packets = pd.to_numeric(df_raw["total_fwd_packets"], errors="coerce")
        total_backward_packets = pd.to_numeric(df_raw["total_backward_packets"], errors="coerce")
        total_length_of_fwd_packets = pd.to_numeric(df_raw["total_length_of_fwd_packets"], errors="coerce")
        total_length_of_bwd_packets = pd.to_numeric(df_raw["total_length_of_bwd_packets"], errors="coerce")
        ack_flag_count = pd.to_numeric(df_raw["ack_flag_count"], errors="coerce")
        psh_flag_count = pd.to_numeric(df_raw["psh_flag_count"], errors="coerce")
        min_packet_length = pd.to_numeric(df_raw["min_packet_length"], errors="coerce")
        max_packet_length = pd.to_numeric(df_raw["max_packet_length"], errors="coerce")

        flag_feat = (
            (flow_duration <= 1_000) &
            (total_fwd_packets <= 2) &
            (total_backward_packets == 1) &
            (total_length_of_fwd_packets <= 8) &
            (total_length_of_bwd_packets <= 6) &
            (ack_flag_count == 0) &
            (psh_flag_count == 1) &
            (min_packet_length == 2) &
            (max_packet_length == 6)
        ).fillna(False)

    return (flag_ip | flag_feat).fillna(False)

def rule_dos(df_raw: pd.DataFrame) -> pd.Series:
    """
    Signature rule to detect DoS / DDoS attacks.
    Looks for specific packet lengths, duration, and lack of ACK flags on port 80 (HTTP).
    """
    need = ["destination_port", "total_length_of_fwd_packets",
            "ack_flag_count", "flow_duration"]
    if not all(c in df_raw.columns for c in need):
        return pd.Series(False, index=df_raw.index)

    dp = pd.to_numeric(df_raw["destination_port"], errors="coerce")
    fl = pd.to_numeric(df_raw["total_length_of_fwd_packets"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    ac = pd.to_numeric(df_raw["ack_flag_count"], errors="coerce")
    du = pd.to_numeric(df_raw["flow_duration"], errors="coerce").replace([np.inf, -np.inf], np.nan)

    return ((dp == 80) & (fl >= 6) & (fl <= 36) & (ac == 0) & (du < 2_000_000)).fillna(False)

def rule_brute(df_raw: pd.DataFrame) -> pd.Series:
    """
    Signature rule for Brute Force attacks (specifically FTP/SSH).
    Checks for high packet activity on standard authentication ports (21 and 22).
    """
    if "destination_port" not in df_raw.columns:
        return pd.Series(False, index=df_raw.index)

    dp = pd.to_numeric(df_raw["destination_port"], errors="coerce")
    on_auth_port = dp.isin([21, 22])

    if "total_fwd_packets" in df_raw.columns:
        fp = pd.to_numeric(df_raw["total_fwd_packets"], errors="coerce").replace([np.inf, -np.inf], np.nan)
        return (on_auth_port & (fp >= 1)).fillna(False)

    return on_auth_port.fillna(False)

# ---------------------------------------------------------------------
# 4. Noisy-OR fusion
# ---------------------------------------------------------------------
def signature_confidence(flags: Dict[str, pd.Series],
                         confidences: Dict[str, float]) -> np.ndarray:
    """Converts the boolean (True/False) signature flags into numerical confidence scores."""
    n = max((len(f) for f in flags.values()), default=0)
    out = np.zeros(n, dtype=float)
    for name, flag in flags.items():
        conf = float(confidences.get(name, 0.5))
        out = np.maximum(out, flag.astype(float).values * conf)
    return out

def noisy_or_fuse(p_anom: np.ndarray, p_sig: np.ndarray) -> np.ndarray:
    """
    Mathematical fusion of the anomaly and signature scores.
    This effectively combines probabilities so that if either layer is highly confident, 
    the overall system flags the traffic as malicious.
    """
    return 1.0 - (1.0 - np.asarray(p_anom)) * (1.0 - np.asarray(p_sig))

# ---------------------------------------------------------------------
# 5. CSV schema validation
# ---------------------------------------------------------------------
def validate_csv(df: pd.DataFrame, required_features: List[str]) -> Tuple[List[str], List[str], Dict[str, int]]:
    """
    Checks if the uploaded network dataset matches the format expected by the model.
    This is crucial for ensuring the system doesn't crash if an SMB admin uploads 
    the wrong type of log file.
    """
    errors, warnings, stats = [], [], {}

    if df is None or len(df) == 0:
        errors.append("The uploaded CSV is empty.")
        return errors, warnings, stats

    if len(df.columns) < 10:
        errors.append(
            f"Only {len(df.columns)} columns detected. "
            "CIC-IDS2017 CSVs usually have around 80 columns. "
            "This does not look like the expected format."
        )

    canon = canonicalise_cols(df)
    present = [f for f in required_features if f in canon.columns]
    missing = [f for f in required_features if f not in canon.columns]
    coverage = len(present) / max(1, len(required_features))

    stats = {
        "rows": len(df),
        "columns": len(df.columns),
        "feature_coverage_pct": round(coverage * 100, 1),
        "missing_count": len(missing),
    }

    # If too many features are missing, stop execution to prevent inaccurate results.
    if coverage < 0.5:
        errors.append(
            f"Only {coverage:.0%} of expected features are present. "
            "This CSV does not match the model schema."
        )
    elif coverage < 1.0:
        warnings.append(
            f"{len(missing)} feature(s) missing - these will be zero-filled. "
            f"Example: {missing[:3]}"
        )

    return errors, warnings, stats

# ---------------------------------------------------------------------
# 6. Artifact loading
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts(folder: str):
    """
    Loads the trained Random Forest and Decision Tree models, alongside the data scaler.
    Uses Streamlit caching to avoid reloading the files from the disk every time 
    the user interacts with the dashboard.
    """
    rf = joblib.load(f"{folder}/rf_phase1_model.pkl")
    dt = joblib.load(f"{folder}/dt_phase1_model.pkl")
    scaler = joblib.load(f"{folder}/scaler_phase1.pkl")

    with open(f"{folder}/features_phase1.json") as f:
        features = json.load(f)
    features = canonicalise_feature_list(features)

    with open(f"{folder}/meta_phase1.json") as f:
        meta = json.load(f)

    threshold = float(meta.get("threshold", 0.5))
    rule_confs = RULE_CONFIDENCES_DEFAULT.copy()
    rule_confs.update(meta.get("fusion", {}).get("rule_confidences", {}))
    return rf, dt, scaler, features, meta, threshold, rule_confs

# ---------------------------------------------------------------------
# 7. Alert rationale
# ---------------------------------------------------------------------
def build_rationale(row_idx: int,
                    anom: np.ndarray,
                    anom_th: float,
                    flags: Dict[str, pd.Series],
                    confs: Dict[str, float]) -> str:
    """
    Creates a human-readable explanation for WHY a specific alert was triggered.
    Highly valuable for SMB network administrators who may lack advanced cybersecurity expertise.
    """
    parts = []
    if anom[row_idx] >= anom_th:
        parts.append(f"Anomaly (RF conf {anom[row_idx]:.2f})")
    for name, flag in flags.items():
        if bool(flag.iloc[row_idx]):
            parts.append(f"Rule:{name} (w={confs.get(name, 0.5):.2f})")
    return " + ".join(parts) if parts else "Below threshold"

# ---------------------------------------------------------------------
# 8. UI - Header + sidebar
# ---------------------------------------------------------------------
# Building the visual layout of the Streamlit dashboard
st.title("SMB Hybrid Intrusion Detection System")
st.caption(
    "Hybrid network intrusion detection for SMBs. "
    "Signature rules + Random Forest anomaly detection. "
    "Noisy-OR fusion on the CIC-IDS2017 feature schema."
)

# Sidebar for configuration and settings
with st.sidebar:
    st.header("Artifacts")
    artifact_dir = st.text_input(
        "Artifact folder",
        value=ARTIFACT_DIR_DEFAULT,
        help="Folder with rf_phase1_model.pkl etc."
    )

    # Attempt to load models based on the folder path provided
    try:
        rf, dt, scaler, features, meta, default_th, rule_confs = load_artifacts(artifact_dir)
        st.success(f"Artifacts loaded ({len(features)} features)")
        loaded = True
    except Exception as e:
        st.error(f"Couldn't load artifacts: {e}")
        loaded = False

    if loaded:
        st.header("Detection settings")
        th = st.slider(
            "Fused score threshold",
            0.01, 0.99, float(default_th), 0.01,
            help="Applied to the noisy-OR fused score (anomaly + signatures)."
        )

        st.subheader("Signature rules")
        enable_ps    = st.checkbox("PortScan rule", value=True)
        uniq_th      = st.slider("  Unique ports per source_ip", 5, 100, 20, 1)
        enable_dos   = st.checkbox("DoS / DDoS rule", value=True)
        enable_brute = st.checkbox("Brute Force rule (FTP/SSH)", value=True)

        with st.expander("Rule confidences (fusion weights)"):
            ps_w    = st.slider("PortScan weight", 0.1, 1.0, float(rule_confs.get("portscan", 0.75)), 0.05)
            dos_w   = st.slider("DoS weight",      0.1, 1.0, float(rule_confs.get("dos", 0.70)), 0.05)
            brute_w = st.slider("Brute weight",    0.1, 1.0, float(rule_confs.get("brute", 0.70)), 0.05)
            rule_confs = {"portscan": ps_w, "dos": dos_w, "brute": brute_w}

        # Toggleable visualisations for the dashboard
        st.header("Display options")
        show_fi      = st.checkbox("Feature importance chart", value=True)
        show_compare = st.checkbox("RF vs Decision Tree comparison", value=True)
        show_perattk = st.checkbox("Per-attack-type metrics (if labels present)", value=True)
        show_bench   = st.checkbox("Runtime benchmarks", value=True)

# ---------------------------------------------------------------------
# 9. Main body
# ---------------------------------------------------------------------
if not loaded:
    st.info("Set the correct artifact folder path in the sidebar.")
    st.stop()

# Input section: Upload custom CSV or use the pre-loaded demo
st.subheader("1  Traffic Input")
col_upload, col_demo = st.columns([3, 1])
with col_upload:
    upload = st.file_uploader("Upload a CIC-IDS2017-style CSV", type=["csv"])
with col_demo:
    demo_btn = st.button("Load demo CSV", use_container_width=True)

df_raw = None
if upload is not None:
    try:
        df_raw = pd.read_csv(upload)
    except Exception as e:
        st.error(f"Failed to parse the uploaded CSV: {e}")
elif demo_btn:
    try:
        df_raw = load_demo_csv(artifact_dir)
    except Exception as e:
        st.error(f"Couldn't load demo CSV: {e}")

if df_raw is None:
    st.info("Upload a CSV or click Load demo CSV to begin.")
    st.stop()

# --- Validate ----------------------------------------------------------
# Check if the uploaded dataset is healthy before running the detection engine
errors, warnings, stats = validate_csv(df_raw, features)

cv1, cv2, cv3 = st.columns(3)
cv1.metric("Rows", f"{stats.get('rows', 0):,}")
cv2.metric("Columns", stats.get("columns", 0))
cv3.metric("Feature coverage", f"{stats.get('feature_coverage_pct', 0):.0f}%")

if errors:
    for e in errors:
        st.error(e)
    st.stop()
for w in warnings:
    st.warning(w)

# ---------------------------------------------------------------------
# 10. Pipeline: canon -> rules -> numeric -> scale -> predict -> fuse
# ---------------------------------------------------------------------
raw = canonicalise_cols(df_raw)

# 1. Run the signature-based rules FIRST (Fast pattern matching)
flags: Dict[str, pd.Series] = {}
flags["portscan"] = rule_portscan(raw, uniq_th) if enable_ps else pd.Series(False, index=raw.index)
flags["dos"]      = rule_dos(raw)               if enable_dos else pd.Series(False, index=raw.index)
flags["brute"]    = rule_brute(raw)             if enable_brute else pd.Series(False, index=raw.index)

# 2. Clean the data to prepare it for the Anomaly (Machine Learning) layer
proc = drop_identifier_columns(raw)
if "source_ip" in proc.columns:
    proc = proc.drop(columns=["source_ip"], errors="ignore")
if "src_ip" in proc.columns:
    proc = proc.drop(columns=["src_ip"], errors="ignore")

for c in list(proc.columns):
    if "label" in c or c in {"y", "attack_type"}:
        proc = proc.drop(columns=[c], errors="ignore")

X = safe_numeric(proc)

for c in features:
    if c not in X.columns:
        X[c] = 0.0
X = X[features]

# --- Benchmarking Start ---
# Tracks CPU and RAM usage to ensure it aligns with the SMB hardware requirements
proc_h = psutil.Process()
gc.collect() # Garbage collection to free up memory

# Warm-up predictions to avoid latency spikes during tracking
warm_n = min(100, len(X))
_ = rf.predict_proba(scaler.transform(X.head(warm_n).values))
_ = dt.predict(scaler.transform(X.head(warm_n).values))

mem_pre = proc_h.memory_info().rss / (1024**2)

# Timing the Random Forest execution
t0 = time.time()
Xs = scaler.transform(X.values)
rf_proba = rf.predict_proba(Xs)[:, 1]
t_rf = time.time() - t0

# Timing the Decision Tree execution (used as baseline)
t0 = time.time()
dt_proba = dt.predict_proba(Xs)[:, 1]
dt_pred_live = (dt_proba >= th).astype(int)
t_dt = time.time() - t0

mem_post = proc_h.memory_info().rss / (1024**2)
# --- Benchmarking End ---

# Combine rule results and machine learning results using Noisy-OR
sig_conf_vec = signature_confidence(flags, rule_confs)
fused = noisy_or_fuse(rf_proba, sig_conf_vec)
final_pred = (fused >= th).astype(int)

# ---------------------------------------------------------------------
# 11. Output - results table + rationale
# ---------------------------------------------------------------------
# Append our predictions back to the original dataset for display
out = raw.copy()
out["anomaly_score"]        = rf_proba
out["signature_confidence"] = sig_conf_vec
out["fused_score"]          = fused
out["portscan_flag"]        = flags["portscan"].astype(int).values
out["dos_flag"]             = flags["dos"].astype(int).values
out["brute_flag"]           = flags["brute"].astype(int).values
out["final_pred"]           = final_pred
out["final_label"]          = np.where(final_pred == 1, "attack", "benign")
out["rationale"] = [
    build_rationale(i, rf_proba, th, flags, rule_confs) for i in range(len(out))
]

# ---------------------------------------------------------------------
# 12. Summary KPIs
# ---------------------------------------------------------------------
# Top-level metrics displayed on the dashboard for quick situational awareness
st.subheader("2  Detection Summary")
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Rows scanned",    f"{len(out):,}")
k2.metric("Attacks flagged", f"{int((final_pred == 1).sum()):,}")
k3.metric("Benign",          f"{int((final_pred == 0).sum()):,}")
k4.metric("PortScan hits",   f"{int(flags['portscan'].sum()):,}")
k5.metric("DoS hits",        f"{int(flags['dos'].sum()):,}")
k6.metric("Brute hits",      f"{int(flags['brute'].sum()):,}")

# ---------------------------------------------------------------------
# 13. Ground-truth evaluation
# ---------------------------------------------------------------------
# If the uploaded dataset has a label column, we can calculate accuracy and effectiveness.
label_col = next((c for c in raw.columns if "label" in c and c != "final_label"), None)
at_col    = "attack_type" if "attack_type" in raw.columns else None

if label_col:
    st.subheader("3  Evaluation Against Ground Truth")
    y_true_str = raw[label_col].astype(str).str.strip().str.lower()
    y_true_bin = (y_true_str != "benign").astype(int)

    rf_pred = (rf_proba >= th).astype(int)

    def _metrics(y, yp, yproba=None):
        """Calculates standard classification metrics: Precision, Recall, F1, FPR, etc."""
        cm = confusion_matrix(y, yp, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        prec = tp / (tp + fp) if tp + fp else 0
        rec  = tp / (tp + fn) if tp + fn else 0
        f1   = 2 * prec * rec / (prec + rec) if prec + rec else 0
        fpr  = fp / (fp + tn) if fp + tn else 0
        acc  = (tp + tn) / len(y) if len(y) else 0
        a = None
        if yproba is not None and len(np.unique(y)) > 1:
            fpr_c, tpr_c, _ = roc_curve(y, yproba)
            a = float(auc(fpr_c, tpr_c))
        return dict(cm=cm, acc=acc, prec=prec, rec=rec, f1=f1, fpr=fpr, auc=a)

    m_fused = _metrics(y_true_bin, final_pred, fused)
    m_anom  = _metrics(y_true_bin, rf_pred, rf_proba)
    m_dt    = _metrics(y_true_bin, dt_pred_live, dt_proba)

    col_cm, col_metrics = st.columns([1.2, 1])
    with col_cm:
        # Plotting the Confusion Matrix to visually demonstrate False Positives/Negatives
        fig, ax = plt.subplots(figsize=(3.6, 3.0), dpi=110)
        disp = ConfusionMatrixDisplay(
            m_fused["cm"],
            display_labels=["Benign", "Attack"]
        )
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title("Confusion Matrix - Hybrid (fused)", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.set_xlabel("Predicted label", fontsize=9)
        ax.set_ylabel("True label", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

    with col_metrics:
        # Displays if we have met the PPRS target of F1 > 0.85 and FPR < 0.03
        st.markdown("**Hybrid Detection (Signature + Anomaly)**")
        st.metric("Accuracy",  f"{m_fused['acc']:.3f}")
        st.metric("Precision", f"{m_fused['prec']:.3f}")
        st.metric("Recall",    f"{m_fused['rec']:.3f}")
        st.metric("F1 score",  f"{m_fused['f1']:.3f}")
        st.metric("FPR",       f"{m_fused['fpr']:.3f}")

        target_f1  = float(meta.get("targets", {}).get("min_f1", 0.85))
        target_fpr = float(meta.get("targets", {}).get("max_fpr", 0.03))
        pass_f1  = "PASS" if m_fused["f1"]  >= target_f1  else "FAIL"
        pass_fpr = "PASS" if m_fused["fpr"] <= target_fpr else "FAIL"
        st.caption(f"PPRS targets - F1 >= {target_f1}: {pass_f1} | FPR <= {target_fpr}: {pass_fpr}")

    # ROC curves - Rendered compactly. Shows the true positive vs false positive tradeoff.
    st.markdown("#### ROC curves")
    roc_l, roc_c, roc_r = st.columns([1, 2, 1])
    with roc_c:
        fig, ax = plt.subplots(figsize=(4.0, 3.2), dpi=110)
        for label_, m, proba in [
            ("Hybrid (fused)", m_fused, fused),
            ("Anomaly only",   m_anom,  rf_proba),
        ]:
            if m["auc"] is not None:
                fpr_c, tpr_c, _ = roc_curve(y_true_bin, proba)
                ax.plot(fpr_c, tpr_c, lw=1.8, label=f"{label_} (AUC = {m['auc']:.3f})")
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
        ax.set_xlabel("False Positive Rate", fontsize=9)
        ax.set_ylabel("True Positive Rate",  fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8, loc="lower right")
        ax.set_title("ROC - Hybrid vs Anomaly-only", fontsize=10)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

    # Quantitative ablation study.
    # This directly addresses the IPD feedback asking to prove the Hybrid approach 
    # is actually better than just using Anomaly detection on its own.
    st.markdown("#### Hybrid vs Anomaly-only - Ablation Study")
    abl = pd.DataFrame({
        "Metric":       ["Accuracy", "Precision", "Recall", "F1 score", "FPR", "AUC"],
        "Anomaly only": [m_anom["acc"], m_anom["prec"], m_anom["rec"], m_anom["f1"], m_anom["fpr"], m_anom["auc"] or 0],
        "Hybrid fused": [m_fused["acc"], m_fused["prec"], m_fused["rec"], m_fused["f1"], m_fused["fpr"], m_fused["auc"] or 0],
    })

    def _hl(r):
        a, h = r["Anomaly only"], r["Hybrid fused"]
        hybrid_better = a <= h if r["Metric"] != "FPR" else h <= a
        return ["", "", "background-color:#1a7a4a; color:white;" if hybrid_better else ""]

    st.dataframe(
        abl.style.apply(_hl, axis=1).format({"Anomaly only": "{:.3f}", "Hybrid fused": "{:.3f}"}),
        use_container_width=True,
        hide_index=True
    )

    # Comparing Random Forest against the baseline Decision Tree.
    if show_compare:
        st.markdown("#### Model Comparison - Random Forest vs Decision Tree")
        comp = pd.DataFrame({
            "Metric":        ["Accuracy", "Precision", "Recall", "F1 score", "FPR", "AUC"],
            "Random Forest": [m_anom["acc"], m_anom["prec"], m_anom["rec"], m_anom["f1"], m_anom["fpr"], m_anom["auc"] or 0],
            "Decision Tree": [m_dt["acc"], m_dt["prec"], m_dt["rec"], m_dt["f1"], m_dt["fpr"], m_dt["auc"] or 0],
        })

        def _hl2(r):
            rf_v, dt_v = r["Random Forest"], r["Decision Tree"]
            rf_better = rf_v <= dt_v if r["Metric"] == "FPR" else rf_v >= dt_v
            return [
                "",
                "background-color:#1a7a4a; color:white;" if rf_better else "",
                "background-color:#1a7a4a; color:white;" if not rf_better else "",
            ]

        st.dataframe(
            comp.style.apply(_hl2, axis=1).format({"Random Forest": "{:.3f}", "Decision Tree": "{:.3f}"}),
            use_container_width=True,
            hide_index=True
        )

    # Granular view to see which specific attacks the system catches best.
    if show_perattk and at_col:
        st.markdown("#### Per-attack-type Detection Performance")
        rows = []
        at_series = raw[at_col].astype(str).str.lower()

        for atk in sorted(set(at_series) - {"benign", "nan", ""}):
            mask = (at_series == atk) | (at_series == "benign")
            if mask.sum() == 0:
                continue

            y_sub = y_true_bin[mask].values
            p_sub = final_pred[mask.values]
            fused_sub = fused[mask.values]

            if len(np.unique(y_sub)) < 2:
                continue

            m = _metrics(y_sub, p_sub, fused_sub)
            rows.append({
                "Attack type": atk,
                "n": int(mask.sum()),
                "Precision": m["prec"],
                "Recall": m["rec"],
                "F1": m["f1"],
                "FPR": m["fpr"],
                "AUC": m["auc"] or 0,
            })

        if rows:
            df_atk = pd.DataFrame(rows)
            st.dataframe(
                df_atk.style.format({c: "{:.3f}" for c in ["Precision", "Recall", "F1", "FPR", "AUC"]}),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No per-attack breakdown available in this upload.")
else:
    st.info("Upload a labelled CSV (with a Label column) to see evaluation metrics.")

# ---------------------------------------------------------------------
# 14. Feature importance
# ---------------------------------------------------------------------
# This visually shows which network characteristics (e.g., flow duration) 
# were most important in deciding if traffic was an attack or not.
if show_fi and hasattr(rf, "feature_importances_"):
    st.subheader("4  Feature Importance (Random Forest)")
    top_n = st.slider("Show top N features", 5, min(30, len(features)), 15,
                      help="Controls how many features are plotted.")
    fi = (
        pd.DataFrame({"feature": features, "importance": rf.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    fi_l, fi_c, fi_r = st.columns([1, 3, 1])
    with fi_c:
        row_h = 0.32
        fig_h = max(3.0, row_h * len(fi) + 1.0)
        fig, ax = plt.subplots(figsize=(6.5, fig_h), dpi=110)
        ax.barh(fi["feature"][::-1], fi["importance"][::-1],
                color="#2a4d74", edgecolor="#1a3a5a")
        ax.set_xlabel("Gini importance", fontsize=10)
        ax.set_title(f"Top {top_n} features driving the Random Forest",
                     fontsize=11, pad=10)
        ax.tick_params(axis="y", labelsize=9)
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="x", alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

    with st.expander("Feature importance table"):
        st.dataframe(
            fi.rename(columns={"feature": "Feature", "importance": "Importance"})
              .style.format({"Importance": "{:.4f}"}),
            use_container_width=True, hide_index=True,
        )

# ---------------------------------------------------------------------
# 15. Runtime benchmarks
# ---------------------------------------------------------------------
# Explicit hardware validation. The PPRS dictated this system must work on
# small-business machines (Dual-Core CPU, 8GB RAM). This block proves it.
if show_bench:
    st.subheader("5  Runtime Benchmarks - SMB Hardware Validation")
    rf_throughput = len(Xs) / t_rf if t_rf > 0 else 0
    dt_throughput = len(Xs) / t_dt if t_dt > 0 else 0
    mem_delta = mem_post - mem_pre

    def _fmt_ms(sec: float) -> str:
        ms = sec * 1000
        if ms < 1:
            return f"{ms:.2f} ms"
        if ms < 100:
            return f"{ms:.1f} ms"
        return f"{ms:.0f} ms"

    b1, b2, b3 = st.columns(3)
    b1.metric("RF inference", _fmt_ms(t_rf), f"{rf_throughput:,.0f} flows/s")
    b2.metric("DT inference", _fmt_ms(t_dt), f"{dt_throughput:,.0f} flows/s")
    b3.metric("RAM delta", f"{mem_delta:+.1f} MB")

    sys_info = pd.DataFrame({
        "Property": ["Python", "Logical cores", "Physical cores", "Total RAM", "Process RAM (post-scan)"],
        "Value": [
            platform.python_version(),
            psutil.cpu_count(),
            psutil.cpu_count(logical=False),
            f"{psutil.virtual_memory().total / (1024**3):.1f} GB",
            f"{mem_post:.1f} MB",
        ],
    })
    with st.expander("Host system details"):
        st.dataframe(sys_info, use_container_width=True, hide_index=True)

    smb_ok_cores = (psutil.cpu_count() or 0) >= 2
    smb_ok_ram = psutil.virtual_memory().total >= 7 * (1024**3)
    smb_ok_throughput = rf_throughput >= 500
    smb_status = "meets SMB target" if (smb_ok_cores and smb_ok_ram and smb_ok_throughput) else "below SMB target"
    st.caption("SMB target (>=2 cores, >=8 GB, >=500 flows/s): " + smb_status)

# ---------------------------------------------------------------------
# 16. Top alerts + download
# ---------------------------------------------------------------------
# Allows the SMB admin to review the highest-threat traffic and export it.
st.subheader("6  Top Alerts (Highest Fused Score)")
preview_cols = [
    c for c in [
        "anomaly_score", "signature_confidence", "fused_score",
        "portscan_flag", "dos_flag", "brute_flag",
        "final_label", "rationale"
    ] if c in out.columns
]

if label_col and label_col in out.columns:
    preview_cols.append(label_col)
if at_col and at_col in out.columns:
    preview_cols.append(at_col)

top = out.sort_values("fused_score", ascending=False).head(50)
st.dataframe(top[preview_cols], use_container_width=True)

csv_bytes = out.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download full results CSV",
    data=csv_bytes,
    file_name="nids_phase1_predictions.csv",
    mime="text/csv",
)

# ---------------------------------------------------------------------
# 17. Footer
# ---------------------------------------------------------------------
with st.expander("Model and artifact metadata (for reproducibility)"):
    st.json({
        "version": meta.get("version", "unknown"),
        "trained": meta.get("timestamp_utc", "unknown"),
        "features": len(features),
        "threshold_default": default_th,
        "fusion": meta.get("fusion", {}),
        "targets": meta.get("targets", {}),
        "targets_met": meta.get("targets_met", {}),
        "train_counts": meta.get("counts", {}),
    })