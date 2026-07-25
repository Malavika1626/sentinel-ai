"""
SENTINEL AI — Backend API (FastAPI)
=======================================
On startup, runs the full pipeline once (synthetic data -> ML detection ->
risk trajectory -> AI investigator) and caches the results in memory. A
hackathon demo doesn't need a database — everything is served from RAM and
recomputed on demand via POST /api/refresh.

Endpoints:
  GET  /api/health
  GET  /api/employees                       -> full risk summary, all employees
  GET  /api/employees/{employee_id}          -> detailed logs + reasons
  GET  /api/employees/{employee_id}/investigation -> AI investigation report
  POST /api/employees/{employee_id}/feedback -> mark as false positive
  POST /api/refresh                          -> regenerate data + rerun pipeline
  GET  /api/metrics                          -> precision/recall/F1 vs ground truth
  POST /api/simulate                         -> inject a live what-if threat scenario
"""

import os
import sys
import json
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Make sibling packages importable regardless of where uvicorn is launched from
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "ml"))
sys.path.insert(0, os.path.join(ROOT_DIR, "data"))
sys.path.insert(0, os.path.join(ROOT_DIR, "ai"))

import random

from data.synthetic_data_generator import generate_dataset, inject_insider_anomaly
from ml.anomaly_detection import run_detection_pipeline, compute_role_baselines
from ml.risk_trajectory import run_trajectory_pipeline
from ml.evaluate import evaluate_against_ground_truth
from ai.investigator import investigate_all_flagged

app = FastAPI(title="SENTINEL AI — Insider Threat Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory state
# ---------------------------------------------------------------------------
STATE = {
    "logs_df": None,
    "employees_df": None,
    "baselines": None,       # role-based baselines (needed to rescore after /api/simulate)
    "trajectory_df": None,   # full per-day scored history (for charts)
    "summary_df": None,      # one row per employee (severity, risk, trend)
    "reports": {},           # employee_id -> AI investigation report
    "false_positives": set(),
    "ground_truth": None,    # hidden anomalous_employees set, used only by /api/metrics
}


def run_full_pipeline():
    logs_df, employees_df, ground_truth = generate_dataset(output_dir=os.path.join(ROOT_DIR, "data"))
    scored_df, baselines = run_detection_pipeline(logs_df)
    trajectory_df, summary_df = run_trajectory_pipeline(scored_df, baselines, employees_df)
    summary_records = json.loads(summary_df.to_json(orient="records"))
    reports = investigate_all_flagged(summary_records)

    STATE["logs_df"] = logs_df
    STATE["employees_df"] = employees_df
    STATE["baselines"] = baselines
    STATE["trajectory_df"] = trajectory_df
    STATE["summary_df"] = summary_df
    STATE["reports"] = reports
    STATE["false_positives"] = set()
    STATE["ground_truth"] = ground_truth


def rescore_from_logs():
    """
    Reruns detection + trajectory (NOT data generation) on whatever is
    currently in STATE['logs_df']. Used by /api/simulate so injecting a
    fresh anomaly into one employee doesn't require regenerating the
    entire 90-day dataset from scratch.
    """
    scored_df, baselines = run_detection_pipeline(STATE["logs_df"])
    trajectory_df, summary_df = run_trajectory_pipeline(scored_df, baselines, STATE["employees_df"])
    STATE["baselines"] = baselines
    STATE["trajectory_df"] = trajectory_df
    STATE["summary_df"] = summary_df


@app.on_event("startup")
def on_startup():
    run_full_pipeline()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class FeedbackRequest(BaseModel):
    is_false_positive: bool = True
    note: Optional[str] = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"status": "ok", "employees_loaded": STATE["summary_df"] is not None}


@app.get("/api/employees")
def get_employee_summary():
    """Full company-wide risk summary — powers the heatmap + alert queue."""
    if STATE["summary_df"] is None:
        raise HTTPException(503, "Pipeline not yet initialized")

    records = json.loads(STATE["summary_df"].to_json(orient="records"))
    for rec in records:
        rec["is_false_positive"] = rec["employee_id"] in STATE["false_positives"]
        rec["has_investigation"] = rec["employee_id"] in STATE["reports"]
    return {"employees": records, "count": len(records)}


@app.get("/api/employees/{employee_id}")
def get_employee_detail(employee_id: str):
    """Detailed daily logs + reasons + rolling risk trajectory for charting."""
    summary_df = STATE["summary_df"]
    trajectory_df = STATE["trajectory_df"]
    if summary_df is None:
        raise HTTPException(503, "Pipeline not yet initialized")

    row = summary_df[summary_df["employee_id"] == employee_id]
    if row.empty:
        raise HTTPException(404, f"Employee {employee_id} not found")

    emp_history = trajectory_df[trajectory_df["employee_id"] == employee_id].sort_values("day_index")
    history_records = emp_history[[
        "day_index", "date", "risk_score", "rolling_risk", "trend_slope_14d",
        "login_hour", "file_access_count", "data_transfer_mb", "external_transfer", "is_weekend",
    ]].to_dict(orient="records")

    summary_record = json.loads(row.iloc[0:1].to_json(orient="records"))[0]
    summary_record["is_false_positive"] = employee_id in STATE["false_positives"]

    return {
        "summary": summary_record,
        "daily_history": history_records,
    }


@app.get("/api/employees/{employee_id}/investigation")
def get_investigation(employee_id: str):
    """AI-generated investigation summary + recommended action."""
    if employee_id not in STATE["summary_df"]["employee_id"].values:
        raise HTTPException(404, f"Employee {employee_id} not found")

    report = STATE["reports"].get(employee_id)
    if report is None:
        return {
            "employee_id": employee_id,
            "available": False,
            "message": "No AI investigation report — this employee was not flagged as Medium/High severity.",
        }
    report["available"] = True
    return report


@app.post("/api/employees/{employee_id}/feedback")
def submit_feedback(employee_id: str, feedback: FeedbackRequest):
    """Human-in-the-loop: analyst marks an alert as a false positive."""
    if STATE["summary_df"] is None or employee_id not in STATE["summary_df"]["employee_id"].values:
        raise HTTPException(404, f"Employee {employee_id} not found")

    if feedback.is_false_positive:
        STATE["false_positives"].add(employee_id)
    else:
        STATE["false_positives"].discard(employee_id)

    return {
        "employee_id": employee_id,
        "is_false_positive": employee_id in STATE["false_positives"],
        "note": feedback.note,
    }


@app.post("/api/refresh")
def refresh_pipeline():
    """Regenerates synthetic data and reruns the entire detection pipeline."""
    run_full_pipeline()
    return {"status": "refreshed", "employees": len(STATE["summary_df"])}


@app.get("/api/metrics")
def get_metrics():
    """
    Objective proof the detection works: precision/recall/F1/FPR of the
    model's High/Medium flags against the hidden ground-truth anomalous
    employee list. Ground truth is never used by the detection pipeline
    itself — only here, for evaluation.
    """
    if STATE["summary_df"] is None or STATE["ground_truth"] is None:
        raise HTTPException(503, "Pipeline not yet initialized")
    return evaluate_against_ground_truth(STATE["summary_df"], STATE["ground_truth"])


@app.post("/api/simulate")
def simulate_new_threat():
    """
    Live "what-if" demo: picks a random currently-Low-severity employee,
    injects a fresh insider-threat pattern into their most recent 7-10 days
    (reusing the same inject_insider_anomaly() used by the data generator),
    rescores everyone, and returns the before/after risk score + severity
    for that employee so judges can watch detection happen live.
    """
    summary_df = STATE["summary_df"]
    logs_df = STATE["logs_df"]
    if summary_df is None or logs_df is None:
        raise HTTPException(503, "Pipeline not yet initialized")

    low_severity_ids = summary_df[summary_df["severity"] == "Low"]["employee_id"].tolist()
    if not low_severity_ids:
        raise HTTPException(400, "No Low-severity employees currently available to simulate on")

    target_id = random.choice(low_severity_ids)
    before_row = summary_df[summary_df["employee_id"] == target_id].iloc[0]
    before_risk = float(before_row["rolling_risk_7d"])
    before_severity = before_row["severity"]
    role = before_row["role"]

    # Inject a fresh anomaly pattern into that employee's most recent 7-10 days
    window_len = random.randint(7, 10)
    max_day = int(logs_df["day_index"].max())
    target_mask = logs_df["employee_id"] == target_id

    for offset in range(window_len):
        day = max_day - window_len + 1 + offset
        row_mask = target_mask & (logs_df["day_index"] == day)
        if not row_mask.any():
            continue
        is_weekend = bool(logs_df.loc[row_mask, "is_weekend"].iloc[0])
        vals = inject_insider_anomaly(role, day_index_in_anomaly_window=offset, severity=1.1)
        if is_weekend:
            vals["file_access_count"] = int(vals["file_access_count"] * 0.6)
            vals["data_transfer_mb"] = round(vals["data_transfer_mb"] * 0.6, 2)
        for col, val in vals.items():
            logs_df.loc[row_mask, col] = val

    STATE["logs_df"] = logs_df
    # Record this simulated injection in ground truth too, so /api/metrics
    # keeps scoring honestly against everything we've actually injected —
    # not just the original 5 from dataset generation.
    STATE["ground_truth"]["anomalous_employees"][target_id] = {
        "start_day": max_day - window_len + 1,
        "window_len": window_len,
        "source": "live_simulation",
    }
    rescore_from_logs()

    new_summary_df = STATE["summary_df"]
    after_row = new_summary_df[new_summary_df["employee_id"] == target_id].iloc[0]
    after_risk = float(after_row["rolling_risk_7d"])
    after_severity = after_row["severity"]

    # If the employee is now flagged, get them a fresh AI investigation too
    if after_severity in ("High", "Medium"):
        after_record = json.loads(after_row.to_frame().T.to_json(orient="records"))[0]
        new_reports = investigate_all_flagged([after_record])
        STATE["reports"].update(new_reports)

    return {
        "employee_id": target_id,
        "role": role,
        "injected_window_days": window_len,
        "before": {"risk_score": before_risk, "severity": before_severity},
        "after": {"risk_score": after_risk, "severity": after_severity},
    }


# ---------------------------------------------------------------------------
# Serve the frontend dashboard as static files (single deployable unit)
# ---------------------------------------------------------------------------
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
