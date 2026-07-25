"""
SENTINEL AI — AI Investigator Layer (Claude API)
====================================================
For each flagged (Medium/High) employee, calls the Claude API to produce:
  - a professional, human-readable investigation summary
  - a recommended action from a FIXED list
  - a confidence label

Guardrails:
  - The model is given ONLY the structured behavioral data we computed
    (risk score, trend, reasons) — never told to guess at intent.
  - System prompt explicitly forbids inventing facts and forbids accusing
    the employee of a crime; everything must be framed as a behavioral
    pattern that requires human review, not a verdict.
  - Output is constrained to strict JSON so the backend can parse it
    reliably.
"""

import os
import json
import anthropic

ALLOWED_ACTIONS = [
    "Continue Monitoring",
    "Schedule HR Check-in",
    "Restrict External Data Access",
    "Escalate to Security Team Immediately",
]

SYSTEM_PROMPT = f"""You are a security-analysis assistant embedded in an insider-threat
monitoring dashboard called SENTINEL AI. You will be given structured behavioral data
about one employee: a risk score, a risk trend, and a list of specific data-backed
reasons an anomaly-detection model flagged them.

STRICT RULES:
1. You MUST NOT invent, assume, or add any fact that is not present in the provided data.
2. You MUST NOT accuse the employee of a crime, theft, or wrongdoing. Never state or imply
   guilt. Frame everything as an unusual BEHAVIORAL PATTERN that statistically deviates
   from their role baseline and warrants human review — nothing more.
3. You MUST NOT speculate about the employee's motives, personal life, or intentions.
4. Your recommended_action MUST be exactly one of this fixed list (verbatim):
   {json.dumps(ALLOWED_ACTIONS)}
5. Output ONLY valid JSON matching this schema, with no markdown fences, no preamble,
   no commentary outside the JSON:
   {{
     "summary": "2-4 sentence professional investigation summary written for an HR/security reviewer",
     "recommended_action": "<one of the fixed list above>",
     "confidence": "Low" | "Medium" | "High",
     "key_signals": ["short phrase", "short phrase", ...]
   }}
"""


def build_user_prompt(employee_summary: dict) -> str:
    payload = {
        "employee_id": employee_summary["employee_id"],
        "role": employee_summary["role"],
        "current_risk_score_0_100": employee_summary["current_risk_score"],
        "rolling_7day_avg_risk_score_0_100": employee_summary["rolling_risk_7d"],
        "risk_trend_slope_over_14_days": employee_summary["trend_slope_14d"],
        "severity_classification": employee_summary["severity"],
        "data_backed_reasons": employee_summary["reasons"],
    }
    return (
        "Analyze the following flagged employee behavioral data and produce your "
        "structured JSON output per the system rules:\n\n"
        f"{json.dumps(payload, indent=2)}"
    )


def _client():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY environment variable is not set. "
            "Set it before calling the AI investigator layer."
        )
    return anthropic.Anthropic(api_key=api_key)


def _mock_investigation(employee_summary: dict) -> dict:
    """
    Deterministic, template-based fallback used ONLY when ANTHROPIC_API_KEY
    is not set. This lets the dashboard demo end-to-end before a key is
    plugged in. It is clearly labeled as mock output and mirrors the same
    JSON schema real Claude API calls return, so swapping in a real key
    requires zero frontend/backend changes.
    """
    reasons = employee_summary.get("reasons", [])
    severity = employee_summary["severity"]
    top_reasons = "; ".join(reasons[:3]) if reasons else "no specific reasons on file"

    action = "Continue Monitoring"
    if severity == "High" and employee_summary["trend_slope_14d"] > 1.0:
        action = "Escalate to Security Team Immediately"
    elif severity == "High":
        action = "Restrict External Data Access"
    elif severity == "Medium":
        action = "Schedule HR Check-in"

    return {
        "employee_id": employee_summary["employee_id"],
        "summary": (
            f"[MOCK - no ANTHROPIC_API_KEY set] Employee {employee_summary['employee_id']} "
            f"({employee_summary['role']}) shows a {severity.lower()}-severity behavioral risk "
            f"pattern (rolling risk score {employee_summary['rolling_risk_7d']}/100, trend slope "
            f"{employee_summary['trend_slope_14d']}). Contributing signals: {top_reasons}. "
            f"This reflects a statistical deviation from the employee's role baseline and "
            f"warrants human review; it is not a determination of wrongdoing."
        ),
        "recommended_action": action,
        "confidence": "Medium",
        "key_signals": reasons[:4],
    }


def investigate_employee(employee_summary: dict, model: str = "claude-sonnet-4-6") -> dict:
    """
    Calls the Claude API for a single flagged employee and returns a
    validated dict. Falls back to a safe default structure if the model
    output can't be parsed, so the pipeline never crashes on a bad response.
    """
    client = _client()
    user_prompt = build_user_prompt(employee_summary)

    response = client.messages.create(
        model=model,
        max_tokens=600,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    raw_text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ).strip()

    # Defensive cleanup in case the model wraps output in a code fence anyway
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = {
            "summary": "AI investigator response could not be parsed. Manual review recommended.",
            "recommended_action": "Schedule HR Check-in",
            "confidence": "Low",
            "key_signals": [],
        }

    if parsed.get("recommended_action") not in ALLOWED_ACTIONS:
        parsed["recommended_action"] = "Schedule HR Check-in"

    parsed["employee_id"] = employee_summary["employee_id"]
    return parsed


def investigate_all_flagged(summary_records: list, model: str = "claude-sonnet-4-6") -> dict:
    """
    Runs the AI investigator over every Medium/High severity employee.
    Returns a dict keyed by employee_id -> investigation report.
    Low-severity employees are skipped entirely to save API calls, since
    the problem only requires investigation reports for flagged employees.
    """
    reports = {}
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    for emp in summary_records:
        if emp["severity"] in ("High", "Medium"):
            if not has_key:
                reports[emp["employee_id"]] = _mock_investigation(emp)
                continue
            try:
                reports[emp["employee_id"]] = investigate_employee(emp, model=model)
            except Exception as e:
                reports[emp["employee_id"]] = {
                    "employee_id": emp["employee_id"],
                    "summary": f"AI investigator call failed: {e}",
                    "recommended_action": "Schedule HR Check-in",
                    "confidence": "Low",
                    "key_signals": [],
                }
    return reports


if __name__ == "__main__":
    with open("data/employee_summary.json") as f:
        summary_records = json.load(f)

    reports = investigate_all_flagged(summary_records)
    with open("data/investigation_reports.json", "w") as f:
        json.dump(reports, f, indent=2)

    print(json.dumps(reports, indent=2))
    print(f"\nGenerated {len(reports)} investigation reports -> data/investigation_reports.json")
