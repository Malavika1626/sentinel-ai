"""
SENTINEL AI — Behavioral Baseline + ML Anomaly Detection
==========================================================
1. Computes ROLE-BASED baselines (mean/std) for login hour, file access
   count, and data transfer volume — a Finance employee's "normal" is
   different from an Intern's "normal", so we never compare across roles.
2. Engineers features: z-score deviations from the employee's own role
   baseline, late-night flag, external-transfer flag, weekend flag.
3. Runs an unsupervised Isolation Forest (per role) to flag anomalies
   without any static if/else thresholds.
4. Converts the raw anomaly score into a normalized 0-100 daily risk score.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURE_COLUMNS = [
    "login_hour_z", "file_access_z", "transfer_z",
    "late_night_flag", "external_transfer_flag", "weekend_flag",
]


def compute_role_baselines(logs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Role baselines are computed ONLY from each role's own weekday activity,
    so weekday-vs-weekend and role-vs-role differences don't get treated as
    'anomalies' by accident.
    """
    weekday_logs = logs_df[~logs_df["is_weekend"]]
    baselines = weekday_logs.groupby("role").agg(
        login_hour_mean=("login_hour", "mean"),
        login_hour_std=("login_hour", "std"),
        file_access_mean=("file_access_count", "mean"),
        file_access_std=("file_access_count", "std"),
        transfer_mean=("data_transfer_mb", "mean"),
        transfer_std=("data_transfer_mb", "std"),
    ).reset_index()
    return baselines


def engineer_features(logs_df: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    df = logs_df.merge(baselines, on="role", how="left")

    eps = 1e-6
    df["login_hour_z"] = (df["login_hour"] - df["login_hour_mean"]) / (df["login_hour_std"] + eps)
    df["file_access_z"] = (df["file_access_count"] - df["file_access_mean"]) / (df["file_access_std"] + eps)
    df["transfer_z"] = (df["data_transfer_mb"] - df["transfer_mean"]) / (df["transfer_std"] + eps)

    # Late night = before 5am or after 9:30pm
    df["late_night_flag"] = ((df["login_hour"] >= 21.5) | (df["login_hour"] <= 5)).astype(int)
    df["external_transfer_flag"] = df["external_transfer"].astype(int)
    df["weekend_flag"] = df["is_weekend"].astype(int)

    return df


def run_isolation_forest(features_df: pd.DataFrame, contamination=0.08, random_state=42) -> pd.DataFrame:
    """
    Fits ONE Isolation Forest PER ROLE, so an employee's activity is only
    ever judged against peers who do the same job. contamination=0.08 is a
    prior estimate of what fraction of role-days are expected to be
    unusual — it doesn't hard-code who is anomalous, it just shapes how
    conservative the forest is when carving out outlier regions.
    """
    scored_parts = []
    for role, group in features_df.groupby("role"):
        X = group[FEATURE_COLUMNS].values
        model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
        )
        model.fit(X)
        # decision_function: higher = more normal, lower/negative = more anomalous
        raw_scores = model.decision_function(X)
        group = group.copy()
        group["if_raw_score"] = raw_scores
        scored_parts.append(group)

    return pd.concat(scored_parts, ignore_index=True)


def normalize_risk_score(scored_df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts raw Isolation Forest scores (lower = more anomalous) into an
    intuitive 0-100 risk score (higher = more risky), normalized per role
    so scores are comparable within a peer group.
    """
    df = scored_df.copy()
    df["risk_score"] = 0.0

    for role, group in df.groupby("role"):
        scores = group["if_raw_score"]
        # Invert so higher = riskier, then min-max scale to 0-100
        inverted = -scores
        lo, hi = inverted.min(), inverted.max()
        span = (hi - lo) if (hi - lo) > 1e-9 else 1.0
        normalized = ((inverted - lo) / span) * 100
        df.loc[group.index, "risk_score"] = normalized.round(2)

    return df


def run_detection_pipeline(logs_df: pd.DataFrame) -> pd.DataFrame:
    baselines = compute_role_baselines(logs_df)
    features_df = engineer_features(logs_df, baselines)
    scored_df = run_isolation_forest(features_df)
    result_df = normalize_risk_score(scored_df)
    return result_df, baselines


if __name__ == "__main__":
    logs_df = pd.read_csv("data/employee_logs.csv")
    result_df, baselines = run_detection_pipeline(logs_df)
    print(baselines)
    print(result_df[["employee_id", "date", "risk_score"]].sort_values("risk_score", ascending=False).head(15))
    result_df.to_csv("data/scored_logs.csv", index=False)
    print("Saved data/scored_logs.csv")
