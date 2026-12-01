# PRD: Cloud-Deployed ML Prediction API on AWS

## 1. Problem
Trained models sit in notebooks. Teams need a stable HTTP service that returns predictions with validation, logging and predictable uptime.

## 2. Goals
- Serve a trained scikit-learn model through a FastAPI service on AWS EC2 (Linux).
- p95 latency under 100 ms for single predictions.
- Survive reboots and crashes with no manual action.
- Be reproducible: anyone can redeploy from the README in under 30 minutes.

## 3. Non-goals (v1)
Auto-scaling, model retraining pipelines, user accounts, GPU inference.

## 4. Users
- **Client developer**: calls the API from an app.
- **Maintainer (you)**: deploys, monitors, swaps models.

## 5. Functional requirements
| ID | Requirement | Priority |
|----|-------------|----------|
| F1 | `GET /health` returns status and model version | Must |
| F2 | `POST /predict` accepts a feature array, returns label and probability | Must |
| F3 | `POST /predict/batch` accepts up to 500 rows | Should |
| F4 | `GET /model/info` returns metrics, features, trained date | Should |
| F5 | Pydantic validation, 422 on bad input | Must |
| F6 | Optional API key header `X-API-Key` | Should |
| F7 | Interactive docs at `/docs` | Must |

## 6. Non-functional requirements
Availability via systemd restart; HTTPS via Nginx and Let's Encrypt; structured JSON logs; secrets in environment variables; least-privilege security group.

## 7. Success metrics
p95 latency, error rate under 1%, uptime above 99% over 30 days, redeploy time.

## 8. Milestones
1. Local API and tests. 2. EC2 provisioned. 3. systemd + Nginx. 4. HTTPS and API key. 5. Monitoring and README.

## 9. Risks
Model file drift (mitigate with versioned filenames); open ports (security group review); cost (use t3.small, set a billing alarm).
