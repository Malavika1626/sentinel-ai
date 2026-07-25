"""
SENTINEL AI — Validation Metrics (Precision / Recall / F1)
==============================================================
Compares the model's flagged employees (severity == High or Medium) against
data/ground_truth.json (the hidden set of employees we actually injected
insider-threat behavior into). This is evaluation-only — it never feeds
back into the detection pipeline, it just proves the pipeline works.

Definitions used here:
  - Positive (flagged)   = employee severity is High or Medium
  - Actual positive       = employee_id is a key in ground_truth.json's
                            "anomalous_employees"
  - TP = flagged AND actually anomalous
  - FP = flagged AND NOT actually anomalous
  - FN = NOT flagged AND actually anomalous
  - TN = NOT flagged AND NOT actually anomalous

  Precision = TP / (TP + FP)   -> of everyone we flagged, how many were real?
  Recall    = TP / (TP + FN)   -> of everyone who was actually anomalous, how
                                   many did we catch?
  F1        = harmonic mean of precision and recall
  FPR       = FP / (FP + TN)   -> of everyone who was innocent, how many did
                                   we wrongly flag?
"""

import json
import pandas as pd


def evaluate_against_ground_truth(summary_df: pd.DataFrame, ground_truth: dict) -> dict:
    """
    summary_df: the employee summary produced by risk_trajectory.build_employee_summary
                (must have 'employee_id' and 'severity' columns)
    ground_truth: parsed contents of data/ground_truth.json
    """
    actual_anomalous = set(ground_truth["anomalous_employees"].keys())
    all_employee_ids = set(summary_df["employee_id"])
    flagged = set(summary_df[summary_df["severity"].isin(["High", "Medium"])]["employee_id"])

    tp = flagged & actual_anomalous
    fp = flagged - actual_anomalous
    fn = actual_anomalous - flagged
    tn = all_employee_ids - flagged - actual_anomalous

    tp_n, fp_n, fn_n, tn_n = len(tp), len(fp), len(fn), len(tn)

    precision = tp_n / (tp_n + fp_n) if (tp_n + fp_n) > 0 else 0.0
    recall = tp_n / (tp_n + fn_n) if (tp_n + fn_n) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp_n / (fp_n + tn_n) if (fp_n + tn_n) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "confusion_matrix": {
            "true_positives": tp_n,
            "false_positives": fp_n,
            "true_negatives": tn_n,
            "false_negatives": fn_n,
        },
        "total_employees": len(all_employee_ids),
        "total_actual_anomalous": len(actual_anomalous),
        "total_flagged": len(flagged),
        "true_positive_ids": sorted(tp),
        "false_positive_ids": sorted(fp),
        "false_negative_ids": sorted(fn),
    }


def print_report(metrics: dict):
    cm = metrics["confusion_matrix"]
    print("=" * 50)
    print("SENTINEL AI — Model Validation Report")
    print("=" * 50)
    print(f"Precision:            {metrics['precision'] * 100:.1f}%")
    print(f"Recall:               {metrics['recall'] * 100:.1f}%")
    print(f"F1-score:             {metrics['f1_score']:.3f}")
    print(f"False Positive Rate:  {metrics['false_positive_rate'] * 100:.1f}%")
    print("-" * 50)
    print(f"Confusion matrix -> TP: {cm['true_positives']}  FP: {cm['false_positives']}  "
          f"TN: {cm['true_negatives']}  FN: {cm['false_negatives']}")
    print(f"Flagged {metrics['total_flagged']} of {metrics['total_employees']} employees "
          f"(actual anomalous: {metrics['total_actual_anomalous']})")
    if metrics["false_positive_ids"]:
        print(f"False positives: {metrics['false_positive_ids']}")
    if metrics["false_negative_ids"]:
        print(f"False negatives (missed): {metrics['false_negative_ids']}")
    print("=" * 50)


if __name__ == "__main__":
    with open("data/employee_summary.json") as f:
        summary_records = json.load(f)
    summary_df = pd.DataFrame(summary_records)

    with open("data/ground_truth.json") as f:
        ground_truth = json.load(f)

    metrics = evaluate_against_ground_truth(summary_df, ground_truth)
    print_report(metrics)

    with open("data/validation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nSaved data/validation_metrics.json")
