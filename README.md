# Predictify — Cloud-Deployed ML Prediction Platform

A production-ready FastAPI + scikit-learn inference platform scoring **32 domain-engineered SaaS retention & risk features**, complete with a **6-page operational web console**, Pydantic v2 validation, optional `X-API-Key` auth, Prometheus `/metrics`, live p50/p95/p99 telemetry, structured JSON logging, and reproducible AWS EC2 deployment via Nginx, systemd, and Let's Encrypt.

---

## Web Platform Pages (All Live & Operational)

| Route | Workspace | Key Capabilities |
|-------|-----------|------------------|
| `/` | **Overview Board** | Masonry command board, search/tag filters, 1-click persona scoring, live p95 latency bars, request trace |
| `/predict-studio` | **Prediction Studio** | Grouped 32-feature editor (Engagement, Usage, Billing, Support, Account), threshold slider, CSV upload/template/export, batch scoring (up to 500 rows) |
| `/model-lab` | **Model Lab** | Accuracy/F1/ROC-AUC/Precision/Recall KPIs, confusion matrix, 32-feature Gini importance chart, live SVG what-if sensitivity curve |
| `/monitoring` | **Monitoring & Telemetry** | Auto-refreshing p50/p95/p99 latency, status & endpoint breakdown, searchable request log, prediction audit history, 10x load burst test, JSON export |
| `/api-console` | **API & Auth Console** | Live runner for every GET/POST endpoint, `X-API-Key` override tester, `X-Process-Time-Ms` header inspector, cURL / Python `httpx` / JS `fetch` codegen |
| `/deploy-center` | **Deploy Center** | Redacted `GET /ops/config` runtime inspector, persistent 8-step EC2 checklist, interactive `scp`/`setup.sh`/`certbot` command builder |
| `/docs` | **Swagger UI** | Interactive OpenAPI 3 documentation (plus `/redoc`) |

---

## Architecture

```text
Client ──HTTPS──> Route 53 / Elastic IP
                       │
                 [ EC2 · Ubuntu 22.04 ]
                 Nginx :443  (TLS, rate limit)
                       │ proxy_pass 127.0.0.1:8000
                 Uvicorn workers (systemd service)
                       │
                 FastAPI app ── loads ──> models/model_v1.joblib (32 features, in memory)
                       │
                 JSON logs ──> journald ──> CloudWatch agent (optional)
```

### Project Layout

```text
app/
  main.py              # FastAPI app, UI routes, inference/telemetry/ops APIs, middleware
  schemas.py           # Pydantic v2 request/response schemas
  model.py             # In-memory joblib loader, batch/named inference, sensitivity sweep
  telemetry.py         # Thread-safe ring buffer, p50/p95/p99 latency, Prometheus metrics
  config.py            # Environment-variable settings (container-ready)
  logging_utils.py     # Single-line JSON formatter
  static/              # Multi-page UI (styles.css, common.js, 6 HTML workspaces)
models/
  model_v1.joblib      # Serialized 32-feature RandomForest pipeline + metadata
tests/
  test_api.py          # pytest + TestClient suite
deploy/
  aws_provisioning.md  # AWS CLI & Console steps (EC2, SG, Elastic IP, billing alarm)
  predict-api.service  # systemd service (non-root user, Restart=always)
  nginx.conf           # Reverse proxy + rate limiting
  setup.sh             # Ubuntu 22.04 bootstrap script
train.py               # Deterministic 32-feature model training script
requirements.txt       # Python dependencies
```

---

## Local Setup (Under 5 Minutes)

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python train.py
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **`http://127.0.0.1:8000/`** for the dashboard or **`http://127.0.0.1:8000/docs`** for Swagger UI.

### Run Tests

```bash
pytest -v
# With pytest-cov installed:
pytest -v --cov=app --cov-report=term-missing
```

### Environment Variables

All runtime config comes from environment variables (see [.env.example](file:///d:/p1_ml_prediction_api/.env.example)):

| Variable | Default | Purpose |
|----------|---------|---------|
| `APP_ENV` | `development` | Environment label logged at startup |
| `MODEL_PATH` | `models/model_v1.joblib` | Path to serialized model bundle |
| `API_KEY` | *(unset)* | When set, `/predict`, `/predict/named`, and `/predict/batch` require matching `X-API-Key` |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `MAX_BATCH_SIZE` | `500` | Maximum rows accepted by `POST /predict/batch` |

---

## API Examples (`curl`)

Set `HOST=http://127.0.0.1:8000` (local) or `HOST=https://api.yourdomain.com` (EC2):

```bash
# 1. Health / readiness / liveness
curl -s "$HOST/health"
curl -s "$HOST/ready"
curl -s "$HOST/live"

# 2. Model metadata, 32-feature catalog & sample vector
curl -s "$HOST/model/info"
curl -s "$HOST/api/sample?preset=high_risk"

# 3. Single prediction (32-feature array; add -H "X-API-Key: <key>" if API_KEY is set)
curl -s -X POST "$HOST/predict" \
  -H "Content-Type: application/json" \
  -d "$(curl -s "$HOST/api/sample?preset=high_risk")"

# 4. Telemetry & Prometheus metrics
curl -s "$HOST/api/telemetry"
curl -s "$HOST/metrics"
```

---

## Deploying to AWS EC2

1. Provision the `t3.small` Ubuntu 22.04 instance, least-privilege security group (`22` from your IP, `80`/`443` public), Elastic IP, and CloudWatch billing alarm using [deploy/aws_provisioning.md](file:///d:/p1_ml_prediction_api/deploy/aws_provisioning.md).
2. Upload the repository and run the server bootstrap script:
   ```bash
   scp -i predictify-key.pem -r . ubuntu@<ELASTIC_IP>:~/p1_ml_prediction_api
   ssh -i predictify-key.pem ubuntu@<ELASTIC_IP>
   cd ~/p1_ml_prediction_api && sudo bash deploy/setup.sh
   ```
3. Set a production API key in `/etc/predict-api.env` (never commit secrets) and restart:
   ```bash
   sudo sed -i "s/^API_KEY=.*/API_KEY=$(openssl rand -hex 32)/" /etc/predict-api.env
   sudo systemctl restart predict-api
   ```
4. Enable HTTPS with Let's Encrypt (once a DNS `A` record points to your Elastic IP):
   ```bash
   sudo certbot --nginx -d api.yourdomain.com --non-interactive --agree-tos -m you@example.com --redirect
   sudo certbot renew --dry-run
   ```
5. Verify reboot resilience:
   ```bash
   sudo reboot
   sudo systemctl status predict-api
   curl -s https://api.yourdomain.com/health
   ```

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|--------------|-----|
| **`502 Bad Gateway`** from Nginx | Uvicorn (`predict-api.service`) is stopped or crashed on startup. | Run `sudo systemctl status predict-api` and `sudo journalctl -u predict-api -n 50 --no-pager`. Confirm `127.0.0.1:8000` is listening and `models/model_v1.joblib` exists. |
| **`422 Unprocessable Entity`** | Wrong feature count (expected 32 floats), missing named key, `NaN`/`Infinity`, or batch $> 500$ rows. | Check `GET /model/info` for the exact 32-feature schema and inspect `detail` in the response. |
| **`predict-api.service` won't start** | Missing/unreadable `/etc/predict-api.env`, wrong ownership under `/opt/predict-api`, or missing `MODEL_PATH`. | Verify `sudo chown -R predictapi:predictapi /opt/predict-api` and `sudo chmod 640 /etc/predict-api.env`. |
| **`401 Unauthorized`** | `API_KEY` is set in `/etc/predict-api.env` and `X-API-Key` header was missing or mismatched. | Pass `-H "X-API-Key: <value>"` or enter the key in the top bar of the Predictify web console. |

---

## AWS Cost Note

- **EC2 `t3.small` (on-demand, `us-east-1`):** ~\$0.0208/hour (~**\$15–\$16/month** if running 24/7).
- **EBS `20 GiB gp3`:** ~\$1.60/month.
- **Elastic IP:** Free while attached to a running instance; charged ~\$0.005/hour if unassociated or attached to a stopped instance.
- **Safety guardrail:** Enable the CloudWatch **\$20 USD billing alarm** in `us-east-1` ([deploy/aws_provisioning.md](file:///d:/p1_ml_prediction_api/deploy/aws_provisioning.md)) and stop/terminate the instance when idle.
