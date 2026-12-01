"""Comprehensive API, model, telemetry, UI route, and auth tests for Predictify."""

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.logging_utils import JsonFormatter, configure_logging
from app.main import app
from app.model import ModelNotLoadedError, ModelService
from train import FEATURE_NAMES, train_and_save


class _NoProbaEstimator:
    """Minimal picklable estimator without predict_proba for fallback testing."""

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        return np.array([1 for _ in range(len(matrix))])


@pytest.fixture(scope="session", autouse=True)
def ensure_model_artifact() -> None:
    """Ensure the 32-feature models/model_v1.joblib exists before running API tests."""
    model_path = Path("models/model_v1.joblib")
    if not model_path.is_file():
        train_and_save(model_path)


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch):
    """TestClient with clean default env vars (no API key required)."""
    monkeypatch.setenv("MODEL_PATH", "models/model_v1.joblib")
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setenv("MAX_BATCH_SIZE", "500")
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def sample_vector(client: TestClient) -> list[float]:
    resp = client.get("/api/sample?preset=low_risk")
    assert resp.status_code == 200
    vec = resp.json()["features"]
    assert len(vec) == 32
    return vec


def test_health_ready_live(client: TestClient) -> None:
    for path in ("/health", "/ready"):
        resp = client.get(path)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_version"] == "v2.0"
        assert "X-Process-Time-Ms" in resp.headers

    live = client.get("/live")
    assert live.status_code == 200
    assert live.json() == {"status": "alive"}


@pytest.mark.parametrize(
    "page_path",
    [
        "/",
        "/predict-studio",
        "/model-lab",
        "/monitoring",
        "/api-console",
        "/deploy-center",
        "/docs",
    ],
)
def test_all_ui_pages_and_docs_serve_200(client: TestClient, page_path: str) -> None:
    resp = client.get(page_path)
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]


def test_model_info_has_32_features(client: TestClient) -> None:
    resp = client.get("/model/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "v2.0"
    assert len(body["features"]) == 32
    assert body["features"] == FEATURE_NAMES
    assert len(body["feature_specs"]) == 32
    assert len(body["feature_importances"]) == 32
    assert set(body["presets"].keys()) == {"low_risk", "borderline", "high_risk"}
    assert body["classes"] == ["Low Risk", "High Risk"]
    assert body["n_samples"] == 12000
    for metric_key in ("accuracy", "f1", "precision", "recall", "roc_auc", "confusion_matrix"):
        assert metric_key in body["metrics"]


def test_predict_valid_and_named(
    client: TestClient, sample_vector: list[float]
) -> None:
    resp = client.post("/predict", json={"features": sample_vector, "threshold": 0.5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] in {"Low Risk", "High Risk"}
    assert 0.0 <= body["probability"] <= 1.0
    assert 0.0 <= body["positive_probability"] <= 1.0
    assert body["risk_tier"] in {"low", "medium", "high"}
    assert body["model_version"] == "v2.0"
    assert body["latency_ms"] >= 0.0

    named_payload = {
        "features": dict(zip(FEATURE_NAMES, sample_vector, strict=True)),
        "threshold": 0.5,
    }
    named_resp = client.post("/predict/named", json=named_payload)
    assert named_resp.status_code == 200
    assert named_resp.json()["label"] == body["label"]


def test_predict_named_missing_feature_returns_422(
    client: TestClient, sample_vector: list[float]
) -> None:
    partial = dict(zip(FEATURE_NAMES[:-1], sample_vector[:-1], strict=True))
    assert client.post("/predict/named", json={"features": partial}).status_code == 422

    extra = dict(zip(FEATURE_NAMES, sample_vector, strict=True))
    extra["unknown_col"] = 1.0
    assert client.post("/predict/named", json={"features": extra}).status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"features": []},
        {"features": [1.0, 2.0, 3.0]},
        {"features": [1.0] * 33},
        {"features": ["bad"] * 32},
    ],
)
def test_predict_invalid_returns_422(client: TestClient, payload: dict) -> None:
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_non_finite_returns_422(
    client: TestClient, sample_vector: list[float]
) -> None:
    bad_vec = list(sample_vector)
    bad_vec[1] = float("nan")
    raw = json.dumps({"features": bad_vec})  # produces NaN literal
    resp = client.post(
        "/predict",
        content=raw,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422

    bad_batch = list(sample_vector)
    bad_batch[0] = float("inf")
    batch_resp = client.post(
        "/predict/batch",
        content=json.dumps({"rows": [bad_batch]}),
        headers={"Content-Type": "application/json"},
    )
    assert batch_resp.status_code == 422


def test_predict_batch_valid_and_limits(
    client: TestClient, sample_vector: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    high_risk = client.get("/api/sample?preset=high_risk").json()["features"]
    resp = client.post("/predict/batch", json={"rows": [sample_vector, high_risk]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert 0 <= body["high_risk_count"] <= 2

    assert client.post("/predict/batch", json={"rows": []}).status_code == 422
    too_many = [sample_vector for _ in range(501)]
    assert client.post("/predict/batch", json={"rows": too_many}).status_code == 422
    assert (
        client.post(
            "/predict/batch", json={"rows": [sample_vector, [1.0, 2.0]]}
        ).status_code
        == 422
    )
    assert client.post("/predict/batch", json={"rows": [[]]}).status_code == 422

    monkeypatch.setenv("MAX_BATCH_SIZE", "2")
    assert (
        client.post(
            "/predict/batch",
            json={"rows": [sample_vector, sample_vector, high_risk]},
        ).status_code
        == 422
    )


def test_sensitivity_telemetry_metrics_and_ops(
    client: TestClient, sample_vector: list[float]
) -> None:
    sens = client.post(
        "/model/sensitivity",
        json={
            "base_features": sample_vector,
            "feature_name": "days_since_last_login",
            "steps": 10,
        },
    )
    assert sens.status_code == 200
    s_body = sens.json()
    assert len(s_body["points"]) == 10
    assert s_body["feature_name"] == "days_since_last_login"

    # Invalid feature name -> 422
    assert (
        client.post(
            "/model/sensitivity",
            json={
                "base_features": sample_vector,
                "feature_name": "nonexistent_feature",
                "steps": 10,
            },
        ).status_code
        == 422
    )

    # Trigger one prediction so history & telemetry record it
    assert client.post("/predict", json={"features": sample_vector}).status_code == 200

    tel = client.get("/api/telemetry")
    assert tel.status_code == 200
    assert tel.json()["total_requests"] >= 1

    hist = client.get("/api/history?limit=10")
    assert hist.status_code == 200
    assert hist.json()["count"] >= 1

    prom = client.get("/metrics")
    assert prom.status_code == 200
    assert "predictify_requests_total" in prom.text

    ops = client.get("/ops/config")
    assert ops.status_code == 200
    assert ops.json()["feature_count"] == 32
    assert ops.json()["api_key_enabled"] is False

    assert client.delete("/api/telemetry").status_code == 200
    assert client.get("/api/history").json()["count"] == 0


def test_api_key_enforcement(
    client: TestClient, sample_vector: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("API_KEY", "super-secret-key")

    assert client.post("/predict", json={"features": sample_vector}).status_code == 401
    assert (
        client.post(
            "/predict",
            json={"features": sample_vector},
            headers={"X-API-Key": "wrong-key"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/predict",
            json={"features": sample_vector},
            headers={"X-API-Key": "super-secret-key"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/predict/batch",
            json={"rows": [sample_vector]},
            headers={"X-API-Key": "super-secret-key"},
        ).status_code
        == 200
    )
    assert client.get("/health").status_code == 200


def test_unloaded_model_returns_503(
    client: TestClient, sample_vector: list[float]
) -> None:
    original = app.state.model_service
    app.state.model_service = ModelService()
    try:
        assert client.get("/health").status_code == 503
        assert client.get("/model/info").status_code == 503
        assert client.get("/api/sample").status_code == 503
        assert client.post("/predict", json={"features": sample_vector}).status_code == 503
        assert (
            client.post("/predict/batch", json={"rows": [sample_vector]}).status_code == 503
        )
        assert (
            client.post(
                "/model/sensitivity",
                json={"base_features": sample_vector, "feature_name": "monthly_logins"},
            ).status_code
            == 503
        )
    finally:
        app.state.model_service = original


def test_model_service_errors_and_predict_fallback(tmp_path: Path) -> None:
    service = ModelService()
    assert not service.is_loaded
    with pytest.raises(ModelNotLoadedError):
        service.get_info()
    with pytest.raises(ModelNotLoadedError):
        service.predict_one([1.0, 2.0])
    with pytest.raises(FileNotFoundError):
        service.load(tmp_path / "missing.joblib")

    bad_file = tmp_path / "bad.joblib"
    joblib.dump({"not_model": 123}, bad_file)
    with pytest.raises(ValueError):
        service.load(bad_file)

    fallback_file = tmp_path / "fallback.joblib"
    joblib.dump(
        {
            "model": _NoProbaEstimator(),
            "model_version": "v-fallback",
            "features": ["f1", "f2"],
            "classes": ["zero", "one"],
        },
        fallback_file,
    )
    service.load(fallback_file)
    label, prob = service.predict_one([0.5, 0.6])
    assert label == "one"
    assert prob == 1.0


def test_json_logging_formatter() -> None:
    logger = configure_logging("DEBUG")
    assert logger.level == logging.DEBUG

    formatter = JsonFormatter()
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        record = logging.LogRecord(
            name="predictify",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Test error",
            args=(),
            exc_info=sys.exc_info(),
        )
        record.extra_fields = {"request_id": "abc-123"}  # type: ignore[attr-defined]
        rendered = json.loads(formatter.format(record))

    assert rendered["level"] == "ERROR"
    assert rendered["message"] == "Test error"
    assert rendered["request_id"] == "abc-123"
    assert "RuntimeError: boom" in rendered["exception"]
