"""
SENTINEL AI — Synthetic Data Generator
========================================
Generates 90 days of daily activity logs for 30 employees across 5 roles.
Injects realistic insider-threat behavior into 5 employees during the last
10-20 days of the period (simulating pre-resignation data exfiltration).

Output: data/employee_logs.csv, data/employees.csv, data/ground_truth.json
(ground_truth.json is for evaluation only — NOT used by the detection model)
"""

import numpy as np
import pandas as pd
import json
import os
from datetime import datetime, timedelta

RNG = np.random.default_rng(42)

ROLES = ["Engineer", "Manager", "Finance", "HR", "Intern"]
N_EMPLOYEES = 30
N_DAYS = 90

# Role-based "normal" behavioral profiles.
# Each role has its own natural rhythm — this is what makes the baselines
# role-specific rather than one global rule for everybody.
ROLE_PROFILES = {
    "Engineer":  {"login_hour_mean": 9.5,  "login_hour_std": 1.3, "file_access_mean": 45, "file_access_std": 12, "transfer_mb_mean": 80,  "transfer_mb_std": 25, "external_prob": 0.03},
    "Manager":   {"login_hour_mean": 8.5,  "login_hour_std": 1.0, "file_access_mean": 30, "file_access_std": 8,  "transfer_mb_mean": 50,  "transfer_mb_std": 15, "external_prob": 0.05},
    "Finance":   {"login_hour_mean": 8.0,  "login_hour_std": 0.8, "file_access_mean": 60, "file_access_std": 15, "transfer_mb_mean": 120, "transfer_mb_std": 30, "external_prob": 0.08},
    "HR":        {"login_hour_mean": 9.0,  "login_hour_std": 1.0, "file_access_mean": 35, "file_access_std": 10, "transfer_mb_mean": 40,  "transfer_mb_std": 12, "external_prob": 0.04},
    "Intern":    {"login_hour_mean": 10.0, "login_hour_std": 1.5, "file_access_mean": 20, "file_access_std": 7,  "transfer_mb_mean": 25,  "transfer_mb_std": 10, "external_prob": 0.02},
}


def make_employees():
    employees = []
    per_role = N_EMPLOYEES // len(ROLES)
    emp_id = 1
    for role in ROLES:
        for _ in range(per_role):
            employees.append({
                "employee_id": f"EMP{emp_id:03d}",
                "name": f"{role} Employee {emp_id}",
                "role": role,
            })
            emp_id += 1
    return pd.DataFrame(employees)


def generate_normal_day(role, is_weekend):
    profile = ROLE_PROFILES[role]
    # Weekends: much lower activity for everyone (normal, not suspicious)
    weekend_factor = 0.15 if is_weekend else 1.0

    login_hour = RNG.normal(profile["login_hour_mean"], profile["login_hour_std"])
    login_hour = float(np.clip(login_hour, 5, 23))

    file_access_count = max(0, RNG.normal(profile["file_access_mean"], profile["file_access_std"]) * weekend_factor)
    data_transfer_mb = max(0, RNG.normal(profile["transfer_mb_mean"], profile["transfer_mb_std"]) * weekend_factor)

    external_transfer = RNG.random() < profile["external_prob"]

    return {
        "login_hour": round(login_hour, 2),
        "file_access_count": int(round(file_access_count)),
        "data_transfer_mb": round(data_transfer_mb, 2),
        "external_transfer": bool(external_transfer),
    }


def inject_insider_anomaly(role, day_index_in_anomaly_window, severity=1.0):
    """
    Simulates pre-resignation data exfiltration behavior:
    - Late-night logins (10pm - 3am)
    - Spiked file access (3-6x normal)
    - Large external data transfers
    Severity ramps up gradually over the anomaly window to look like an
    escalating pattern rather than a single obvious spike.
    """
    profile = ROLE_PROFILES[role]
    ramp = min(1.0, 0.35 + day_index_in_anomaly_window * 0.06) * severity

    # Late-night login, sometimes wraps past midnight
    if RNG.random() < 0.7 * ramp + 0.15:
        login_hour = RNG.uniform(22, 26) % 24  # 22:00 - 02:00
    else:
        login_hour = RNG.normal(profile["login_hour_mean"], profile["login_hour_std"])
    login_hour = float(np.clip(login_hour if login_hour >= profile["login_hour_mean"] - 5 else login_hour, 0, 23.9))

    file_spike_mult = RNG.uniform(2.5, 6.0) * (0.5 + 0.5 * ramp)
    file_access_count = max(0, RNG.normal(profile["file_access_mean"] * file_spike_mult, profile["file_access_std"]))

    transfer_spike_mult = RNG.uniform(3.0, 8.0) * (0.5 + 0.5 * ramp)
    data_transfer_mb = max(0, RNG.normal(profile["transfer_mb_mean"] * transfer_spike_mult, profile["transfer_mb_std"]))

    external_transfer = RNG.random() < (0.55 * ramp + 0.25)

    return {
        "login_hour": round(login_hour, 2),
        "file_access_count": int(round(file_access_count)),
        "data_transfer_mb": round(data_transfer_mb, 2),
        "external_transfer": bool(external_transfer),
    }


def generate_dataset(output_dir="data"):
    os.makedirs(output_dir, exist_ok=True)

    employees_df = make_employees()

    # Pick 5 employees to become insider-threat cases, spread across roles
    anomalous_ids = list(RNG.choice(employees_df["employee_id"], size=5, replace=False))

    # Each anomalous employee gets a random window length (10-20 days) at
    # the end of the 90-day period, and a random severity multiplier so
    # not all 5 look identical.
    anomaly_windows = {}
    for eid in anomalous_ids:
        window_len = int(RNG.integers(10, 21))
        start_day = N_DAYS - window_len
        severity = float(RNG.uniform(0.8, 1.3))
        anomaly_windows[eid] = {"start_day": start_day, "window_len": window_len, "severity": severity}

    start_date = datetime(2026, 1, 1)
    records = []

    for _, emp in employees_df.iterrows():
        eid = emp["employee_id"]
        role = emp["role"]
        is_anomalous = eid in anomaly_windows

        for day in range(N_DAYS):
            date = start_date + timedelta(days=day)
            is_weekend = date.weekday() >= 5

            if is_anomalous and day >= anomaly_windows[eid]["start_day"]:
                day_idx_in_window = day - anomaly_windows[eid]["start_day"]
                # Anomalies still get suppressed a bit on weekends (fewer people
                # in the building), but not eliminated — insiders often work
                # odd hours including weekends right before leaving.
                vals = inject_insider_anomaly(role, day_idx_in_window, anomaly_windows[eid]["severity"])
                if is_weekend:
                    vals["file_access_count"] = int(vals["file_access_count"] * 0.6)
                    vals["data_transfer_mb"] = round(vals["data_transfer_mb"] * 0.6, 2)
            else:
                vals = generate_normal_day(role, is_weekend)

            records.append({
                "employee_id": eid,
                "role": role,
                "date": date.strftime("%Y-%m-%d"),
                "day_index": day,
                "is_weekend": is_weekend,
                **vals,
            })

    logs_df = pd.DataFrame(records)

    logs_path = os.path.join(output_dir, "employee_logs.csv")
    employees_path = os.path.join(output_dir, "employees.csv")
    gt_path = os.path.join(output_dir, "ground_truth.json")

    logs_df.to_csv(logs_path, index=False)
    employees_df.to_csv(employees_path, index=False)

    ground_truth = {
        "anomalous_employees": {
            eid: {
                "start_day": info["start_day"],
                "start_date": (start_date + timedelta(days=info["start_day"])).strftime("%Y-%m-%d"),
                "window_len": info["window_len"],
                "severity_seed": round(info["severity"], 2),
            }
            for eid, info in anomaly_windows.items()
        },
        "note": "Ground truth for evaluation ONLY. Not visible to the detection model.",
    }
    with open(gt_path, "w") as f:
        json.dump(ground_truth, f, indent=2)

    print(f"Generated {len(logs_df)} log rows for {len(employees_df)} employees over {N_DAYS} days.")
    print(f"Injected anomalies into: {list(anomaly_windows.keys())}")
    print(f"Saved: {logs_path}, {employees_path}, {gt_path}")

    return logs_df, employees_df, ground_truth


if __name__ == "__main__":
    generate_dataset()
