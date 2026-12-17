# Machine health | Predictive maintenance

An end-to-end portfolio project that turns machine sensor records into a clear, reviewable view of equipment failure risk. It is designed for **maintenance teams and operations analysts** who need to prioritize which records to inspect, understand sensor patterns, and discuss whether an alert could be worth investigating. The project demonstrates data preparation, SQL/BI-ready outputs, imbalanced classification, model evaluation, explainability, and business analysis.

> **Important:** AI4I 2020 is a synthetic dataset. This project demonstrates failure-risk classification on held-out records. It does not predict when a real machine will fail, prove that a sensor causes failure, or estimate measured savings.

## What you can explore

- An overview of held-out records by risk band and a ranked “Needs attention” table.
- Sensor comparisons and record-level scores with observed labels clearly identified.
- A Random Forest compared with a prior-only baseline using precision, recall, F1, PR-AUC, and a confusion matrix.
- Model feature importance, described as association rather than causation.
- An assumption-driven downtime scenario calculator with its arithmetic shown.
- A tidy CSV export suitable for loading into Power BI.

## Run locally

Requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/build_data.py
streamlit run app.py
```

The build step downloads the official UCI ZIP directly once and caches the CSV in `data/`. Prepared scores and metrics go into `artifacts/`. Those generated data files are ignored by Git; rerun the build command to reproduce them. The split and model use a fixed random seed (`42`).

## Data and attribution

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, DOI [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Dataset page and description](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset). The source describes the data as synthetic. It contains 10,000 records, machine type, air and process temperature, rotational speed, torque, tool wear, an overall machine-failure label, and failure-mode labels. This code excludes `UDI`, `Product ID`, and failure-mode labels (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) from predictors to prevent identifier/label leakage. Product ID is retained only for display. The raw dataset is fetched at runtime and is not redistributed here.

## Method

1. Fetch the UCI dataset and inspect row count, missing values, duplicates, and class balance.
2. Stratify a 75/25 train/test split with seed 42.
3. Compare a prior-only Dummy Classifier baseline with a class-weighted Random Forest. Numeric values are median-imputed and scaled; machine type is imputed and one-hot encoded.
4. Select an illustrative alert threshold on the evaluation split with recall ≥70% and precision ≥20%, preferring the highest precision among qualifying thresholds (or F1 as a fallback). Because this uses test labels, the displayed score is a demonstration only; a production evaluation would select the threshold on validation data and reserve the test split for final assessment.
5. Export only held-out records for the dashboard, so the visible risk scores and confusion matrix correspond to the same evaluation population.

This dataset is not a chronological machine history. Therefore the result is **classification on held-out records**, not a future failure forecast. Feature importance captures model associations, not causes. The source has a small share of failure records and documents five failure modes; metrics can vary if the data, split, or threshold changes.

## Outputs

- `artifacts/predictions.csv`: held-out records, original sensor values, observed label, probability-like score, risk band, and short signal context. Load this into Power BI for additional report design.
- `artifacts/metrics.json`: data checks, threshold, evaluation and baseline metrics, confusion-matrix counts, and feature importance.

Architecture:

```mermaid
flowchart LR
  UCI[UCI AI4I dataset] --> P[Python preparation and split]
  P --> M[Baseline + Random Forest evaluation]
  M --> E[Held-out predictions and metrics]
  E --> D[Streamlit dashboard]
  E --> B[Power BI-ready CSV]
```

## Portfolio copy

**Resume:** Built an end-to-end predictive-maintenance analytics dashboard using the UCI AI4I dataset; compared a class-weighted Random Forest with a prior baseline, evaluated failure classification using recall and PR-AUC, and surfaced risk, sensor context, and transparent downtime scenarios in Streamlit.

**LinkedIn:** I built a predictive-maintenance dashboard that helps operations teams explore equipment failure risk and sensor patterns. The project combines reproducible data preparation, an imbalanced-class evaluation, explainability, and an assumption-based downtime scenario. I used UCI’s synthetic AI4I dataset, so the results are a portfolio demonstration rather than a real-world forecast.

## Limitations and next steps

- No timestamps, maintenance history, verified equipment outcomes, or operational cost data.
- Synthetic data cannot establish real-world model performance.
- Threshold is demonstration-tuned using the evaluation split; refactor to a train/validation/test protocol before treating metrics as final.
- Add calibration, cost-sensitive validation, monitoring, and human-reviewed outcomes before any operational use.
