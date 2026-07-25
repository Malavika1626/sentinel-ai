"""
SENTINEL AI — Risk Trajectory (Early Warning) + Severity Classification
==========================================================================
Single bad day != insider threat. This module tracks whether risk is
CLIMBING over time — a much stronger, lower-false-positive signal than any
single day's anomaly score.

1. 7-day rolling average risk score per employee
2. 14-day trend slope (linear regression) -> is risk climbing, flat, falling?
3. Severity classification (Low / Medium / High) from current rolling risk
   + trend slope combined
4. Explainability: specific, data-backed reasons per flagged employee
"""

import numpy as np
import pandas as pd


def compute_rolling_risk(scored_df: pd.DataFrame, window=7) -> pd.DataFrame:
    df = scored_df.sort_values(["employee_id", "day_index"]).copy()
    df["rolling_risk"] = (
        df.groupby("employee_id")["risk_score"]
        .transform(lambda s: s.rolling(window=window, min_periods=1).mean())
        .round(2)
    )
    return df


def compute_trend_slope(df: pd.DataFrame, trend_window=14) -> pd.DataFrame:
    """
    Fits a simple linear regression (risk_score ~ day) over the trailing
    `trend_window` days for each employee and stores the slope. A positive
    slope means risk is climbing; this is the early-warning signal.
    """
    slopes = {}
    for eid, group in df.groupby("employee_id"):
        recent = group.sort_values("day_index").tail(trend_window)
        if len(recent) < 3:
            slopes[eid] = 0.0
            continue
        x = recent["day_index"].values.astype(float)
        y = recent["risk_score"].values.astype(float)
        x = x - x.mean()
        denom = (x ** 2).sum()
        slope = float((x * (y - y.mean())).sum() / denom) if denom > 1e-9 else 0.0
        slopes[eid] = round(slope, 3)

    df = df.copy()
    df["trend_slope_14d"] = df["employee_id"].map(slopes)
    return df


def classify_severity(rolling_risk: float, trend_slope: float) -> str:
    """
    Combines CURRENT rolling risk level with the TREND to decide severity.
    A moderate risk score that's climbing fast is treated more seriously
    than a moderate score that's flat or falling (early warning principle).
    """
    trend_boost = 0
    if trend_slope > 1.5:
        trend_boost = 15
    elif trend_slope > 0.5:
        trend_boost = 7
    elif trend_slope < -0.5:
        trend_boost = -5

    adjusted = rolling_risk + trend_boost

    if adjusted >= 65:
        return "High"
    elif adjusted >= 40:
        return "Medium"
    else:
        return "Low"


def generate_reasons(employee_history: pd.DataFrame, baselines_row: pd.Series, lookback=14) -> list:
    """
    Produces specific, data-backed, human-readable reasons for the most
    recent `lookback` days of an employee's activity. These strings feed
    directly into both the dashboard and the AI investigator's context.
    """
    recent = employee_history.sort_values("day_index").tail(lookback)
    reasons = []

    avg_file_access = recent["file_access_count"].mean()
    baseline_file_access = baselines_row["file_access_mean"]
    if baseline_file_access > 0:
        pct_over = ((avg_file_access - baseline_file_access) / baseline_file_access) * 100
        if pct_over > 40:
            reasons.append(f"File access {pct_over:.0f}% above role baseline over the last {lookback} days")

    avg_transfer = recent["data_transfer_mb"].mean()
    baseline_transfer = baselines_row["transfer_mean"]
    if baseline_transfer > 0:
        pct_over_transfer = ((avg_transfer - baseline_transfer) / baseline_transfer) * 100
        if pct_over_transfer > 40:
            reasons.append(f"Data transfer volume {pct_over_transfer:.0f}% above role baseline over the last {lookback} days")

    external_days = int(recent["external_transfer"].sum())
    if external_days >= 2:
        reasons.append(f"External data transfers detected on {external_days} of the last {len(recent)} days")

    late_night_days = int(recent["late_night_flag"].sum())
    if late_night_days >= 2:
        reasons.append(f"Late-night logins (after 9:30pm or before 5am) on {late_night_days} of the last {len(recent)} days")

    weekend_activity = recent[recent["is_weekend"]]
    if len(weekend_activity) > 0 and weekend_activity["file_access_count"].mean() > baseline_file_access * 0.5:
        reasons.append("Unusually high weekend file access relative to role norm")

    high_zscore_days = int((recent["file_access_z"] > 2.5).sum() + (recent["transfer_z"] > 2.5).sum())
    if high_zscore_days >= 3:
        reasons.append(f"{high_zscore_days} statistically extreme deviations (>2.5 std dev) from personal role baseline")

    if not reasons:
        reasons.append("Activity is within normal statistical range for this role; no strong risk indicators.")

    return reasons


def build_employee_summary(df: pd.DataFrame, baselines: pd.DataFrame, employees_df: pd.DataFrame) -> pd.DataFrame:
    """
    Produces the final one-row-per-employee summary table used by the API
    and dashboard: current rolling risk, trend slope, severity, and reasons.
    """
    latest_day = df["day_index"].max()
    summaries = []

    for eid, group in df.groupby("employee_id"):
        group = group.sort_values("day_index")
        latest_row = group[group["day_index"] == latest_day].iloc[0]
        role = latest_row["role"]
        baseline_row = baselines[baselines["role"] == role].iloc[0]

        rolling_risk = float(latest_row["rolling_risk"])
        trend_slope = float(latest_row["trend_slope_14d"])
        severity = classify_severity(rolling_risk, trend_slope)
        reasons = generate_reasons(group, baseline_row)

        emp_meta = employees_df[employees_df["employee_id"] == eid].iloc[0]

        summaries.append({
            "employee_id": eid,
            "name": emp_meta["name"],
            "role": role,
            "current_risk_score": float(latest_row["risk_score"]),
            "rolling_risk_7d": rolling_risk,
            "trend_slope_14d": trend_slope,
            "severity": severity,
            "reasons": reasons,
        })

    summary_df = pd.DataFrame(summaries)
    severity_order = {"High": 0, "Medium": 1, "Low": 2}
    summary_df["_sort"] = summary_df["severity"].map(severity_order)
    summary_df = summary_df.sort_values(["_sort", "rolling_risk_7d"], ascending=[True, False]).drop(columns="_sort")
    return summary_df.reset_index(drop=True)


def run_trajectory_pipeline(scored_df: pd.DataFrame, baselines: pd.DataFrame, employees_df: pd.DataFrame):
    df = compute_rolling_risk(scored_df)
    df = compute_trend_slope(df)
    summary_df = build_employee_summary(df, baselines, employees_df)
    return df, summary_df


if __name__ == "__main__":
    scored_df = pd.read_csv("data/scored_logs.csv")
    baselines = pd.read_csv("data/baselines.csv") if False else None
    employees_df = pd.read_csv("data/employees.csv")

    from anomaly_detection import compute_role_baselines
    logs_df = pd.read_csv("data/employee_logs.csv")
    baselines = compute_role_baselines(logs_df)

    trajectory_df, summary_df = run_trajectory_pipeline(scored_df, baselines, employees_df)
    trajectory_df.to_csv("data/trajectory_logs.csv", index=False)
    summary_df.to_json("data/employee_summary.json", orient="records", indent=2)

    print(summary_df[["employee_id", "role", "severity", "rolling_risk_7d", "trend_slope_14d"]])
    print("\nSaved data/trajectory_logs.csv and data/employee_summary.json")
