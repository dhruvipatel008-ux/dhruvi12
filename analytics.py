"""
analytics.py
Core analytics pipeline for the "Chore Bundling" business question:

    What should the actual service packages contain? Which chores do
    students want bundled together, so the business isn't selling
    a-la-carte when a pre-built "Starter Pack" would convert better?

Implements the analytics-maturity stack used throughout this project:
    1. DESCRIPTIVE  -> what is happening (demand frequencies, KPIs)
    2. DIAGNOSTIC   -> why / what goes together (Apriori market-basket rules)
    3. PREDICTIVE   -> who wants what (KMeans segmentation + classification)
Outlier-robust scaling (RobustScaler) is applied to the numeric profiling
columns (budget / hours / workload) because they are self-reported survey
data prone to outliers, and the scaled values are surfaced in the cluster
profile so the scaling actually has an effect on what's reported.

-------------------------------------------------------------------------
CHANGELOG (bug fixes from the previous version)
-------------------------------------------------------------------------
1. label_segments(): fixed a duplicate-label bug. Persona names were
   assigned purely from fixed thresholds with no uniqueness check, so
   whenever clustering produced more than 3 groups (k != 3), two DIFFERENT
   clusters could silently receive the SAME name (e.g. two clusters both
   named "Core Surface-Clean Crew" at k=4). Any downstream groupby/crosstab
   keyed on that label then merged the two clusters together with no error
   raised. Fixed by disambiguating collisions with a chore-volume qualifier,
   guaranteeing unique labels for any k.
2. run_clustering(): RobustScaler was fit but the transformed output was
   never used anywhere ("fit and discard") despite the docstring implying
   it fed downstream views. Now the scaled numeric columns are actually
   attached to the output frame (out[f"{col}_scaled"]) and a robust-scaled
   summary is included in the profile, so the scaling has a real effect.
3. run_apriori(): the empty-result fallback DataFrame was missing the
   antecedents_str / consequents_str columns that every other code path
   produces. Harmless today only because callers check `.empty` first —
   fixed so the schema is consistent regardless of whether any rules
   were found.
-------------------------------------------------------------------------
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score, f1_score
from mlxtend.frequent_patterns import apriori, association_rules

CHORE_COLS = ["room", "bathroom", "kitchen", "laundry", "ironing",
              "dishwashing", "bedding", "trash", "grocery", "window"]

NUMERIC_COLS = ["household_size", "monthly_budget_aed", "weekly_chore_hours",
                "academic_workload_1_5", "chore_interference_1_5",
                "cleanliness_satisfaction_1_5", "num_chores_selected"]


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def get_basket(df: pd.DataFrame, prefix: str = "sel_") -> pd.DataFrame:
    cols = [c for c in df.columns if c.startswith(prefix)]
    basket = df[cols].astype(bool).copy()
    basket.columns = [c.replace(prefix, "") for c in basket.columns]
    return basket


def run_apriori(basket: pd.DataFrame, min_support: float = 0.12,
                min_lift: float = 1.0, min_confidence: float = 0.4,
                max_len: int = 2) -> pd.DataFrame:
    """Market-basket analysis: which chores co-occur more than chance?"""
    empty_cols = ["antecedents", "consequents", "support", "confidence",
                  "lift", "antecedents_str", "consequents_str"]

    freq = apriori(basket, min_support=min_support, use_colnames=True, max_len=max_len)
    if freq.empty:
        return pd.DataFrame(columns=empty_cols)

    rules = association_rules(freq, metric="lift", min_threshold=min_lift)
    rules = rules[rules["confidence"] >= min_confidence]
    if rules.empty:
        return pd.DataFrame(columns=empty_cols)

    rules = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)

    def fmt(fs):
        return ", ".join(sorted(fs))

    rules["antecedents_str"] = rules["antecedents"].apply(fmt)
    rules["consequents_str"] = rules["consequents"].apply(fmt)
    return rules


def cooccurrence_matrix(basket: pd.DataFrame) -> pd.DataFrame:
    """Lift matrix between every pair of chores (for the heatmap)."""
    cols = basket.columns
    mat = pd.DataFrame(index=cols, columns=cols, dtype=float)
    base_p = basket.mean()
    for a in cols:
        for b in cols:
            if a == b:
                mat.loc[a, b] = np.nan
                continue
            p_ab = (basket[a] & basket[b]).mean()
            denom = base_p[a] * base_p[b]
            mat.loc[a, b] = (p_ab / denom) if denom > 0 else np.nan
    return mat


def run_clustering(df: pd.DataFrame, k: int = 3, random_state: int = 42):
    """
    Segment students by their chore-selection pattern (the basket itself).
    Clustering distance is computed on the binary chore-selection vector
    (already on a common 0/1 scale, so no scaling is needed there).

    RobustScaler IS applied — and actually used — on the numeric profiling
    columns (budget, hours, workload, etc.) so outlier-resistant z-scores
    for those fields are available on the output frame and in the segment
    profile, rather than being computed and discarded.
    """
    basket = get_basket(df, "sel_")
    X = basket.values.astype(float)

    km = KMeans(n_clusters=k, random_state=random_state, n_init=20)
    labels = km.fit_predict(X)

    out = df.copy()
    out["segment"] = labels

    scaler = RobustScaler()
    scaled = scaler.fit_transform(out[NUMERIC_COLS])
    scaled_cols = [f"{c}_scaled" for c in NUMERIC_COLS]
    out[scaled_cols] = scaled  # now actually used, not fit-and-discard

    sel_cols = [f"sel_{c}" for c in basket.columns]
    profile = out.groupby("segment")[sel_cols].mean().round(2)
    profile.columns = list(basket.columns)
    profile["n_students"] = out["segment"].value_counts().sort_index()
    profile["avg_budget_aed"] = out.groupby("segment")["monthly_budget_aed"].mean().round(0)
    profile["avg_hours_week"] = out.groupby("segment")["weekly_chore_hours"].mean().round(1)
    profile["avg_num_chores"] = out.groupby("segment")["num_chores_selected"].mean().round(1)
    # Robust-scaled budget per segment: outlier-resistant view of relative spend
    profile["avg_budget_scaled"] = out.groupby("segment")["monthly_budget_aed_scaled"].mean().round(2)

    return out, profile, km


def label_segments(profile: pd.DataFrame) -> dict:
    """
    Human-readable persona names derived from each cluster's chore profile.
    Guaranteed unique for ANY number of clusters (k=2..5+): a base archetype
    is assigned first, then any duplicates are disambiguated with a
    chore-volume qualifier so two distinct clusters never end up sharing
    the same visible name (see CHANGELOG item 1 above).
    """
    base_labels = {}
    for seg in profile.index:
        row = profile.loc[seg]
        laundry_high = row["laundry"] > 0.6
        dishwashing_high = row["dishwashing"] > 0.6
        n_chores = row["avg_num_chores"]
        if laundry_high and dishwashing_high and n_chores > 6:
            base_labels[seg] = "Full-Service Seekers"
        elif laundry_high and not dishwashing_high:
            base_labels[seg] = "Laundry & Ironing Bundlers"
        elif not laundry_high:
            base_labels[seg] = "Core Surface-Clean Crew"
        else:
            base_labels[seg] = "Mixed-Needs Cleaners"

    from collections import defaultdict
    groups = defaultdict(list)
    for seg, name in base_labels.items():
        groups[name].append(seg)

    final_labels = dict(base_labels)
    for name, segs in groups.items():
        if len(segs) <= 1:
            continue
        segs_sorted = sorted(segs, key=lambda s: profile.loc[s, "avg_num_chores"])
        qualifiers = ["(lighter)", "(moderate)", "(heavier)", "(heaviest)"]
        for i, seg in enumerate(segs_sorted):
            qualifier = qualifiers[i] if i < len(qualifiers) else f"(group {i + 1})"
            final_labels[seg] = f"{name} {qualifier}"

    return final_labels


def run_classifier(df: pd.DataFrame, target_col: str = "q7_preferred_package",
                    test_size: float = 0.2, random_state: int = 42):
    """
    Predictive layer: can chore-selection + demographic features predict the
    package a student says they want? 80/20 split, RandomForest, confusion
    matrix, precision/recall, and 5-fold cross-validation as taught.
    """
    feature_cols = [c for c in df.columns if c.startswith("sel_")] + NUMERIC_COLS
    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=random_state)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    labels_sorted = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }

    cv_scores = cross_val_score(clf, X, y, cv=5)
    importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)

    return {
        "model": clf,
        "labels": labels_sorted,
        "confusion_matrix": cm,
        "metrics": metrics,
        "cv_scores": cv_scores,
        "importances": importances,
        "y_test": y_test,
        "y_pred": y_pred,
    }


def kpis(df: pd.DataFrame) -> dict:
    basket = get_basket(df, "sel_")
    return {
        "n_respondents": len(df),
        "avg_chores_selected": df["num_chores_selected"].mean(),
        "avg_budget": df["monthly_budget_aed"].mean(),
        "avg_weekly_hours": df["weekly_chore_hours"].mean(),
        "pct_want_allinclusive": (df["q10_packaging_preference"] == "One flat all-inclusive package").mean(),
        "pct_custom_mix": (df["q7_preferred_package"] == "None of these - custom mix").mean(),
        "top_chore": basket.mean().idxmax(),
        "top_chore_pct": basket.mean().max(),
    }
