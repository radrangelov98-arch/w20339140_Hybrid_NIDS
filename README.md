# Hybrid Network Intrusion Detection System (NIDS) – Final Year Project

This repository contains the final implementation of my Final Year Project for **6COSC023W Computer Science Final Project**.

The project presents a **hybrid Network Intrusion Detection System (NIDS)** designed for **small and medium-sized businesses (SMBs)**. The system combines a **Random Forest anomaly detector** with three **signature-based rules** for **PortScan**, **denial-of-service (DoS)**, and **brute-force** traffic. These two evidence sources are combined using a **noisy-OR fusion mechanism**.

The prototype is delivered as a **local Streamlit application** that processes **CIC-IDS2017-style CSV flow data** and presents the results through an interactive dashboard.

---

## Project Aim

The aim of this project is to design, implement, and evaluate a lightweight hybrid NIDS suitable for SMB-style use.

The prototype was developed to meet two main performance targets:

- **F1 score ≥ 0.85**
- **False Positive Rate (FPR) ≤ 0.03**

Both targets were met on the held-out CIC-IDS2017 test split.

---

## Project Structure

The project is divided into two main stages:

### 1. Offline Training and Artefact Export

Model training and data preparation were carried out by the author in **Google Colab** during development.

This stage includes:

- dataset preparation
- cleaning and feature selection
- model training
- evaluation
- export of trained artefacts

The notebook is included for reference and evidence of development only.

**Assessors are not expected to retrain the model or run the notebook.**

### 2. Runtime Prototype Application

The deployed prototype runs independently as a **local Streamlit application**.

At runtime, the system:

- loads the pre-trained artefacts
- validates uploaded CSV files
- applies preprocessing
- runs anomaly detection
- applies signature rules
- performs noisy-OR fusion
- displays results in a dashboard
- allows CSV export of processed results

No Google Colab access, Google Drive access, or retraining is required to run the deployed prototype.

---

## Running the Prototype

From the project root directory, run:

```bash
pip install -r requirements.txt
streamlit run app.py

This launches the Streamlit dashboard locally in the browser.

Artefacts and Model Files

The application loads all required files from the artifacts/ directory.

Contents of artifacts/
rf_phase1_model.pkl – trained Random Forest model
dt_phase1_model.pkl – trained Decision Tree baseline model
scaler_phase1.pkl – MinMaxScaler preprocessing object
features_phase1.json – saved selected feature list
meta_phase1.json – metadata, thresholds, and configuration
demo_traffic_anonymised.csv – example input file for demonstration

All required files are bundled locally with the application.

No external credentials, cloud access, or original raw dataset files are required for normal use of the prototype.

Prototype Functionality

The prototype allows the user to:

upload CIC-IDS2017-style CSV flow data
load a demo CSV
validate schema and feature coverage
run Random Forest anomaly detection
apply three signature rules
PortScan
DoS
brute-force
combine both layers using noisy-OR fusion
view:
summary metric cards
rule-hit counts
confusion matrix
ROC curve
top suspicious flows
per-row rationale
export the processed results as a CSV file
Hybrid Detection Logic

The system uses two evidence sources:

Random Forest anomaly probability
Signature confidence from triggered rules

The final fused score is calculated using:

final = 1 − (1 − p_anom)(1 − sig_conf)

This means that either layer can contribute meaningfully to the final decision.

The hybrid approach improves detection coverage while keeping the result explainable and auditable.

Dataset

The prototype uses selected subsets of the CIC-IDS2017 dataset:

Monday benign
Tuesday brute-force
Friday DDoS
Friday PortScan

These subsets were combined into a cleaned dataset of 57,000 rows.

The final feature space was reduced to 50 features after correlation filtering.

Performance Summary

The final system achieved the following headline results:

Hybrid F1 score: 0.9989
Hybrid FPR: 0.0012
Random Forest-only F1: 0.9859
Random Forest-only FPR: 0.0000

The signature layer recovered 85 attacks missed by the anomaly-only model, while adding only 3 false positives among 2,500 benign rows.

Runtime performance

Measured in the deployed application:

~26.3 ms inference time
~95,003 flows per second
~+1.0 MB RAM delta

These results show that the prototype meets the stated SMB hardware target.

Scope and Limitations

This prototype is:

a CSV-based detection engine
a proof-of-concept
a local deployed dashboard
a hybrid IDS prototype for SMB-style use

This prototype is not:

a real-time packet-capture appliance
a full enterprise security platform
a replacement for Snort or Suricata
a complete production IDS deployment

The project focuses on demonstrating:

hybrid detection logic
lightweight deployment
explainable outputs
measurable evaluation
Academic Clarification

The CIC-IDS2017 dataset is used only during the training and evaluation phases.

For assessment and demonstration, the deployed prototype runs independently using pre-trained local artefacts.

The notebook and exported artefacts are included as evidence of development progress and implementation.

Summary

This repository demonstrates:

successful development of a hybrid machine-learning-based NIDS
Integration of Random Forest anomaly detection and signature rules
a working Streamlit prototype
clear separation between offline training and online inference
measurable performance and validated improvement through noisy-OR fusion
Author

Radoslav Rangelov
Student ID: w2033914
Final Year Project - University of Westminster