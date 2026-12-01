# Master Prompt: Build the Cloud-Deployed ML Prediction API

Paste this into Claude Code, Cursor or any coding agent. Attach `prd.md`, `architecture.md` and `design.md`.

---
You are a senior ML platform engineer. Build the project described in the attached docs, step by step. After each phase, stop, show what you did and how to verify it.

**Stack:** Python 3.11, FastAPI, Uvicorn, scikit-learn, joblib, Pydantic v2, pytest, AWS EC2 (Ubuntu 22.04), Nginx, systemd.

**Phase 1: Local app.** Create the layout from architecture.md. Train a small model (iris or a synthetic classifier) in `train.py` and save `models/model_v1.joblib`. Implement `/health`, `/predict`, `/predict/batch`, `/model/info` with Pydantic schemas, an optional `X-API-Key` dependency, JSON logging with latency, and config from env vars.

**Phase 2: Tests.** pytest with TestClient: health, valid predict, invalid input (422), batch limit, API key rejection. Aim for 90% coverage.

**Phase 3: AWS.** Give exact AWS CLI or console steps for: key pair, security group (22 from my IP, 80, 443), t3.small instance, Elastic IP, billing alarm.

**Phase 4: Server setup.** Provide a `deploy/setup.sh` that installs Python, creates a venv, installs requirements, copies the app, installs `predict-api.service` (non-root user, Restart=always) and an Nginx reverse proxy config. Include Let's Encrypt steps.

**Phase 5: UI.** Use `ui_prototype.html` as the visual reference for a static dashboard served at `/` (masonry pins, colors from design.md). Wire the "Try a prediction" pin to the real `/predict` endpoint.

**Phase 6: Docs.** README with architecture diagram, curl examples, troubleshooting (502, 422, service not starting), and a cost note.

**Rules:** no secrets in code; small commits with clear messages; explain every command that changes the server; keep the app container-ready for Project 2; ask before choosing anything not covered by the docs.

**Definition of done:** a public HTTPS URL returns a correct prediction, `systemctl status` is active after a reboot, and tests pass.
