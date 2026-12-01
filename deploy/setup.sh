#!/usr/bin/env bash
# Bootstrap Predictify ML Prediction API on Ubuntu 22.04 EC2.
# Run from the repository root: sudo bash deploy/setup.sh
set -euo pipefail

APP_DIR="/opt/predict-api"
ENV_FILE="/etc/predict-api.env"
SERVICE_USER="predictapi"
SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[1/7] Installing system packages (Python 3.11, Nginx, Certbot, unattended-upgrades)..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y software-properties-common curl nginx certbot python3-certbot-nginx unattended-upgrades
add-apt-repository -y ppa:deadsnakes/ppa
apt-get update -y
apt-get install -y python3.11 python3.11-venv python3.11-dev

# Enable automatic security updates
dpkg-reconfigure -f noninteractive unattended-upgrades

echo "[2/7] Creating non-root service user '${SERVICE_USER}' if missing..."
if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
    useradd --system --no-create-home --shell /usr/sbin/nologin "${SERVICE_USER}"
fi

echo "[3/7] Syncing application files to ${APP_DIR}..."
mkdir -p "${APP_DIR}/models"
cp -r "${SOURCE_DIR}/app" "${APP_DIR}/"
cp "${SOURCE_DIR}/requirements.txt" "${APP_DIR}/requirements.txt"
cp "${SOURCE_DIR}/train.py" "${APP_DIR}/train.py"
if [ -f "${SOURCE_DIR}/models/model_v1.joblib" ]; then
    cp "${SOURCE_DIR}/models/model_v1.joblib" "${APP_DIR}/models/model_v1.joblib"
fi

echo "[4/7] Creating Python 3.11 venv and installing dependencies..."
python3.11 -m venv "${APP_DIR}/.venv"
"${APP_DIR}/.venv/bin/pip" install --upgrade pip
"${APP_DIR}/.venv/bin/pip" install --no-cache-dir -r "${APP_DIR}/requirements.txt"

# Train model on host only if no serialized artifact was copied
if [ ! -f "${APP_DIR}/models/model_v1.joblib" ]; then
    echo "No model_v1.joblib found; running train.py..."
    (cd "${APP_DIR}" && "${APP_DIR}/.venv/bin/python" train.py)
fi

echo "[5/7] Creating ${ENV_FILE} if missing..."
if [ ! -f "${ENV_FILE}" ]; then
    cat <<'EOF' > "${ENV_FILE}"
APP_ENV=production
MODEL_PATH=models/model_v1.joblib
# Set a strong random API_KEY in production (e.g., openssl rand -hex 32)
API_KEY=
LOG_LEVEL=INFO
MAX_BATCH_SIZE=500
EOF
fi
chown root:"${SERVICE_USER}" "${ENV_FILE}"
chmod 640 "${ENV_FILE}"
chown -R "${SERVICE_USER}:${SERVICE_USER}" "${APP_DIR}"

echo "[6/7] Installing and starting systemd service..."
cp "${SOURCE_DIR}/deploy/predict-api.service" /etc/systemd/system/predict-api.service
systemctl daemon-reload
systemctl enable predict-api
systemctl restart predict-api

echo "[7/7] Configuring Nginx reverse proxy..."
cp "${SOURCE_DIR}/deploy/nginx.conf" /etc/nginx/sites-available/predict-api
ln -sf /etc/nginx/sites-available/predict-api /etc/nginx/sites-enabled/predict-api
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl enable nginx
systemctl restart nginx

echo "Done! Verify locally with: curl -s http://127.0.0.1/health"
echo "To enable HTTPS with Let's Encrypt (requires DNS A record pointing here):"
echo "  1. Set server_name yourdomain.com; in /etc/nginx/sites-available/predict-api"
echo "  2. sudo certbot --nginx -d yourdomain.com --non-interactive --agree-tos -m you@example.com --redirect"
echo "  3. sudo certbot renew --dry-run"
