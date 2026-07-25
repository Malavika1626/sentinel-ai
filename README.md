# SENTINEL AI
### Autonomous Threat Hunter for Insider Attacks

A full-stack system that watches employee activity logs, learns what "normal" looks
like for each role, and flags **behavioral drift** toward insider-threat patterns —
before damage is done — using unsupervised ML plus an AI investigator layer.

---

## 1. How it works (plain-English, for judges)

Think of it in four layers, like a funnel:

```
Raw logs  →  "What's normal for THIS role?"  →  "Is today weird?"  →  "Is this a
(90 days)     (role-based baseline)              (Isolation Forest)   pattern, or
                                                                        a one-off?"
                                                                            ↓
                                                                    Risk trajectory
                                                                    (7-day rolling
                                                                     avg + 14-day
                                                                     trend slope)
                                                                            ↓
                                                              Severity + AI-written
                                                              investigation summary
                                                              (Claude API)
```

**Why this beats a rule-based system:** a rule like "flag anyone who transfers
>100MB" either misses slow, careful exfiltration or drowns Finance (who legitimately
move huge files) in false positives. Instead:

1. **Role-based baselines** — an Engineer's normal login hour, file access count,
   and transfer volume is computed separately from a Finance employee's. Nobody is
   judged against a global "average worker."
2. **Isolation Forest** (unsupervised ML, one model per role) learns the *shape* of
   normal multi-dimensional behavior — no one had to hand-write thresholds.
3. **Risk trajectory** — a single bad day (e.g., a big legitimate quarter-end
   transfer) doesn't trigger an alert. We track whether risk is *climbing* over 14
   days, which is what a real pre-resignation exfiltration pattern looks like.
4. **AI Investigator (Claude API)** — turns the numeric signal into a plain-English,
   defensible summary and a fixed recommended action, so a human reviewer isn't
   just staring at a risk score.
5. **Human-in-the-loop feedback** — analysts can mark alerts as false positives,
   which is the honest, deployable version of "AI flags, humans decide."

## 2. Project structure

```
sentinel_ai/
├── data/
│   └── synthetic_data_generator.py   # Step 1: synthetic logs + injected anomalies
├── ml/
│   ├── anomaly_detection.py          # Step 2: baselines + Isolation Forest + risk score
│   └── risk_trajectory.py            # Step 3+4: rolling risk, trend, severity, reasons
├── ai/
│   └── investigator.py               # Step 5: Claude API investigation + recommendation
├── backend/
│   ├── main.py                       # Step 6: FastAPI endpoints
│   └── requirements.txt
├── frontend/
│   └── index.html                    # Step 7: dashboard (heatmap, chart, alert queue)
├── Procfile                          # Step 8: deployment
├── render.yaml
└── requirements.txt
```

## 3. Run it locally

```bash
cd sentinel_ai
pip install -r requirements.txt

# Optional but recommended: without this, the AI Investigator layer runs in
# a clearly-labeled MOCK mode (deterministic template summaries) so the whole
# app still works end-to-end for local testing/demos.
export ANTHROPIC_API_KEY=sk-ant-...

uvicorn backend.main:app --reload --port 8000
```

Open **http://localhost:8000** — the backend serves both the API and the dashboard
from the same origin (no CORS headache, one deployable unit).

To manually re-run individual pipeline stages (useful when explaining the project):

```bash
python3 data/synthetic_data_generator.py   # -> data/employee_logs.csv, ground_truth.json
python3 ml/anomaly_detection.py            # -> data/scored_logs.csv
python3 ml/risk_trajectory.py              # -> data/employee_summary.json
python3 ai/investigator.py                 # -> data/investigation_reports.json
```

## 4. API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness check |
| GET | `/api/employees` | Company-wide risk summary (severity, risk, trend) — powers heatmap + alert queue |
| GET | `/api/employees/{id}` | Full daily log history + rolling risk + reasons — powers the trajectory chart |
| GET | `/api/employees/{id}/investigation` | AI-generated investigation summary + recommended action |
| POST | `/api/employees/{id}/feedback` | `{"is_false_positive": true}` — human-in-the-loop feedback |
| POST | `/api/refresh` | Regenerates synthetic data and reruns the full pipeline |

## 5. Deploying (Render — free tier)

1. Push this folder to a GitHub repo.
2. On [render.com](https://render.com): **New → Blueprint**, point it at the repo.
   `render.yaml` is already configured — it will set the build/start commands
   automatically.
3. When prompted, set the `ANTHROPIC_API_KEY` environment variable (from
   [console.anthropic.com](https://console.anthropic.com)). If you skip this, the
   app still runs fully in mock mode.
4. Deploy. Render gives you a public URL — that's your one working deployed link
   (the same URL serves both the API and the dashboard).

**Railway** works the same way: new project from repo, it auto-detects the
`Procfile`; set `ANTHROPIC_API_KEY` in the Variables tab.

## 6. What to say to judges (unique differentiators)

- **"We don't use static rules — we use unsupervised ML."** Isolation Forest
  learns the shape of normal behavior per role; nothing is hard-coded.
- **"We catch the slow burn, not just the spike."** The 14-day trend slope is our
  early-warning signal — it's the difference between "one weird Tuesday" and "this
  person's risk has been climbing for two weeks," which is what real pre-resignation
  exfiltration looks like.
- **"The AI doesn't just score, it explains and recommends."** The Claude-powered
  investigator layer turns a number into a defensible, human-readable case file with
  a bounded action list — and it's explicitly instructed never to accuse, only to
  describe a behavioral pattern for human review.
- **"It's designed to actually be deployed."** Human-in-the-loop false-positive
  feedback, a single deployable service, and a clean REST API — not just a notebook.

## 7. Honest limitations (worth pre-empting in Q&A)

- Data is synthetic; real deployment would need integration with actual SIEM/DLP log
  sources (e.g., Okta, CrowdStrike, Google Workspace audit logs).
- Isolation Forest is retrained on the full 90-day window each run; a production
  system would use a sliding/incremental retraining schedule.
- The AI Investigator's output is a *decision-support* aid, not an automated
  enforcement action — every recommended action still requires human sign-off, by
  design.
