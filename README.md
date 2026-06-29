# Chore Bundling Dashboard

A Streamlit dashboard answering: **"What should the actual service packages
contain — which chores do students want bundled together?"**

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app expects `data/synthetic_survey_data_bundling_CLEANED.csv` to sit next
to `app.py` (already included).

## What's inside

| File | Purpose |
|---|---|
| `analytics.py` | Core pipeline: descriptive KPIs, Apriori market-basket rules, K-Means segmentation (Robust-Scaled), Random Forest package classifier (80/20 split, confusion matrix, precision/recall, 5-fold CV) |
| `app.py` | Page shell, design tokens, sidebar filters, tab wiring |
| `tabs_brief.py` | Business brief & executive summary |
| `tabs_descriptive.py` | Descriptive analytics — chore demand, demographics, stated bundling preferences |
| `tabs_bundles.py` | Apriori-based bundle discovery — association rules, lift heatmap, exam-week basket |
| `tabs_segments.py` | K-Means student personas and which package each persona wants |
| `tabs_predictor.py` | Random Forest validation of what drives package choice |
| `tabs_packages.py` | Final prescriptive package architecture & recommendation |

## Methodology stack

1. **Descriptive** — chore-selection frequencies, KPIs, demographics
2. **Diagnostic** — Apriori market-basket analysis (support / confidence / lift) to find real co-selected chore pairs
3. **Predictive (segmentation)** — K-Means clustering of chore-selection patterns, Robust-Scaled numeric profiling to limit outlier influence
4. **Predictive (validation)** — Random Forest classifier predicting stated package preference, with train/test split, confusion matrix, precision/recall, and 5-fold cross-validation
5. **Prescriptive** — synthesis into a concrete 4-tier package architecture (Starter, Standard, Full Care, Exam Week Rescue) + Laundry add-on
