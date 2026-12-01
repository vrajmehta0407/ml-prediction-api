# Architecture: ML Prediction API on AWS

## System diagram
```
Client ──HTTPS──> Route 53 / Elastic IP
                       │
                 [ EC2 · Ubuntu 22.04 ]
                 Nginx :443  (TLS, rate limit)
                       │ proxy_pass 127.0.0.1:8000
                 Uvicorn workers (systemd service)
                       │
                 FastAPI app ── loads ──> model.joblib (in memory)
                       │
                 JSON logs ──> journald ──> CloudWatch agent (optional)
```

## Components
| Component | Choice | Why |
|-----------|--------|-----|
| Framework | FastAPI | Typed, async, auto docs |
| Server | Uvicorn (2 workers) | Fast ASGI |
| Process manager | systemd | Auto restart, boot start |
| Reverse proxy | Nginx | TLS, buffering, rate limit |
| Compute | EC2 t3.small | Cheap, simple |
| Model | scikit-learn + joblib | Easy serialization |
| Monitoring | CloudWatch alarms | CPU, status checks, billing |

## Project layout
```
app/
  main.py        # FastAPI app, routes
  schemas.py     # Pydantic models
  model.py       # load + predict
  config.py      # env settings
models/model_v1.joblib
tests/test_api.py
deploy/predict-api.service
deploy/nginx.conf
requirements.txt
```

## Request flow
1. Nginx terminates TLS and forwards to Uvicorn.
2. FastAPI validates the body with Pydantic.
3. The preloaded model returns label and probability.
4. The response and latency are logged as JSON.

## Security
SSH only from your IP; ports 80/443 public; app runs as a non-root user; API key from env; IAM role with no permissions unless CloudWatch is used; OS updates via unattended-upgrades.

## Deployment
Manual first (this project), automated later by Project 2 (Docker + GitHub Actions). Keep the app container-ready: config only from env vars.

## Scaling path
Larger instance, then ALB + Auto Scaling Group, then containers on ECS.
