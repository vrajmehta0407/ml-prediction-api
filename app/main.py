"""FastAPI entrypoint for the Predictify ML Prediction Platform."""

import hmac
import platform
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import sklearn
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Security, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.logging_utils import configure_logging
from app.model import ModelNotLoadedError, ModelService, ModelValidationError
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    NamedPredictRequest,
    PredictionItem,
    PredictRequest,
    PredictResponse,
    SensitivityRequest,
    SensitivityResponse,
)
from app.telemetry import TelemetryStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(
    provided_key: Annotated[str | None, Security(API_KEY_HEADER)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Enforce X-API-Key header when API_KEY is configured in the environment."""
    expected_key = settings.api_key
    if not expected_key:
        return
    if not provided_key or not hmac.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header. Provide a valid API key.",
        )


def _get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def _get_telemetry(request: Request) -> TelemetryStore:
    if not hasattr(request.app.state, "telemetry"):
        request.app.state.telemetry = TelemetryStore()
    return request.app.state.telemetry


def _serve_page(filename: str, fallback_title: str):
    page_path = STATIC_DIR / filename
    if page_path.is_file():
        return FileResponse(page_path)
    return JSONResponse(
        {
            "service": fallback_title,
            "docs": "/docs",
            "health": "/health",
        }
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load configuration, logger, telemetry store, and serialized ML model on startup."""
    settings = get_settings()
    logger = configure_logging(settings.log_level)
    telemetry = TelemetryStore()
    model_service = ModelService()
    model_service.load(settings.model_path)

    app.state.settings = settings
    app.state.logger = logger
    app.state.telemetry = telemetry
    app.state.model_service = model_service

    logger.info(
        "Model loaded",
        extra={
            "extra_fields": {
                "event": "startup",
                "model_version": model_service.version,
                "model_path": settings.model_path,
                "app_env": settings.app_env,
                "n_features": model_service.expected_features,
            }
        },
    )
    yield


app = FastAPI(
    title="Predictify ML Prediction API",
    description=(
        "Production FastAPI + scikit-learn inference platform with 32-feature scoring, "
        "batch prediction, sensitivity analysis, telemetry, and live web console."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return clean 422 JSON even when input contains non-finite floats (NaN/Inf)."""
    clean_errors = [
        {
            "loc": list(err.get("loc", ())),
            "msg": str(err.get("msg", "Invalid request input")),
            "type": str(err.get("type", "value_error")),
        }
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": clean_errors})


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Measure request latency, record telemetry, and emit a structured JSON log."""
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000, 3)
    response.headers["X-Process-Time-Ms"] = str(latency_ms)

    telemetry = getattr(request.app.state, "telemetry", None)
    if telemetry is not None and not request.url.path.startswith("/static"):
        telemetry.record_request(
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=latency_ms,
        )

    logger = getattr(request.app.state, "logger", None)
    model_service = getattr(request.app.state, "model_service", None)
    if logger is not None:
        logger.info(
            "HTTP request",
            extra={
                "extra_fields": {
                    "event": "http_request",
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": latency_ms,
                    "model_version": model_service.version if model_service else "unknown",
                }
            },
        )
    return response


# --- Multi-Page UI Routes ---

@app.get("/", include_in_schema=False)
def serve_dashboard():
    return _serve_page("index.html", "Predictify Overview")


@app.get("/predict-studio", include_in_schema=False)
def serve_predict_studio():
    return _serve_page("predict_studio.html", "Predictify Prediction Studio")


@app.get("/model-lab", include_in_schema=False)
def serve_model_lab():
    return _serve_page("model_lab.html", "Predictify Model Lab")


@app.get("/monitoring", include_in_schema=False)
def serve_monitoring():
    return _serve_page("monitoring.html", "Predictify Monitoring")


@app.get("/api-console", include_in_schema=False)
def serve_api_console():
    return _serve_page("api_console.html", "Predictify API Console")


@app.get("/deploy-center", include_in_schema=False)
def serve_deploy_center():
    return _serve_page("deploy_center.html", "Predictify Deploy Center")


# --- Probes & Health ---

@app.get("/health", response_model=HealthResponse, tags=["ops"])
@app.get("/ready", response_model=HealthResponse, tags=["ops"])
def health(
    model_service: Annotated[ModelService, Depends(_get_model_service)],
    telemetry: Annotated[TelemetryStore, Depends(_get_telemetry)],
) -> HealthResponse:
    """Return readiness status, uptime, and active model version."""
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet. Retry shortly or check MODEL_PATH.",
        )
    return HealthResponse(
        status="ok",
        model_version=model_service.version,
        uptime_seconds=telemetry.uptime_seconds,
    )


@app.get("/live", tags=["ops"])
def liveness() -> dict[str, str]:
    """Lightweight liveness probe indicating the ASGI process is responsive."""
    return {"status": "alive"}


# --- Model Introspection & Sampling ---

@app.get("/model/info", response_model=ModelInfoResponse, tags=["model"])
def model_info(
    model_service: Annotated[ModelService, Depends(_get_model_service)],
) -> ModelInfoResponse:
    """Return model metrics, feature catalog, feature importances, and presets."""
    try:
        info = model_service.get_info()
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    return ModelInfoResponse(**info)


@app.get("/api/sample", tags=["model"])
def sample_features(
    model_service: Annotated[ModelService, Depends(_get_model_service)],
    preset: Annotated[str, Query(description="low_risk, borderline, high_risk, or random")] = "random",
) -> dict[str, Any]:
    """Generate a realistic sample feature vector for testing or demos."""
    try:
        return model_service.sample_vector(preset=preset)
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@app.post("/model/sensitivity", response_model=SensitivityResponse, tags=["model"])
def model_sensitivity(
    payload: SensitivityRequest,
    model_service: Annotated[ModelService, Depends(_get_model_service)],
) -> SensitivityResponse:
    """Compute a what-if probability curve by sweeping a single feature across its range."""
    start = time.perf_counter()
    try:
        curve = model_service.sensitivity_curve(
            base_features=payload.base_features,
            feature_name=payload.feature_name,
            steps=payload.steps,
            threshold=payload.threshold,
        )
    except ModelValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    latency_ms = round((time.perf_counter() - start) * 1000, 3)
    return SensitivityResponse(**curve, latency_ms=latency_ms)


# --- Prediction Endpoints ---

@app.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["prediction"],
)
def predict(
    payload: PredictRequest,
    model_service: Annotated[ModelService, Depends(_get_model_service)],
    telemetry: Annotated[TelemetryStore, Depends(_get_telemetry)],
) -> PredictResponse:
    """Predict label, probability, and risk tier for a single feature vector."""
    start = time.perf_counter()
    try:
        result = model_service.predict_one_rich(
            payload.features, threshold=payload.threshold
        )
    except ModelValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    latency_ms = round((time.perf_counter() - start) * 1000, 3)
    telemetry.record_prediction(
        source="/predict",
        label=result["label"],
        probability=result["probability"],
        latency_ms=latency_ms,
        row_count=1,
    )
    return PredictResponse(
        **result,
        model_version=model_service.version,
        threshold=payload.threshold,
        latency_ms=latency_ms,
    )


@app.post(
    "/predict/named",
    response_model=PredictResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["prediction"],
)
def predict_named(
    payload: NamedPredictRequest,
    model_service: Annotated[ModelService, Depends(_get_model_service)],
    telemetry: Annotated[TelemetryStore, Depends(_get_telemetry)],
) -> PredictResponse:
    """Predict using a dictionary of named features instead of positional array."""
    start = time.perf_counter()
    try:
        ordered = model_service.map_named_features(payload.features)
        result = model_service.predict_one_rich(ordered, threshold=payload.threshold)
    except ModelValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    latency_ms = round((time.perf_counter() - start) * 1000, 3)
    telemetry.record_prediction(
        source="/predict/named",
        label=result["label"],
        probability=result["probability"],
        latency_ms=latency_ms,
        row_count=1,
    )
    return PredictResponse(
        **result,
        model_version=model_service.version,
        threshold=payload.threshold,
        latency_ms=latency_ms,
    )


@app.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["prediction"],
)
def predict_batch(
    payload: BatchPredictRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    model_service: Annotated[ModelService, Depends(_get_model_service)],
    telemetry: Annotated[TelemetryStore, Depends(_get_telemetry)],
) -> BatchPredictResponse:
    """Predict labels and probabilities for up to 500 feature vectors."""
    if len(payload.rows) > settings.max_batch_size:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Batch has {len(payload.rows)} rows; maximum allowed is "
                f"{settings.max_batch_size}."
            ),
        )

    start = time.perf_counter()
    try:
        results = model_service.predict_batch_rich(
            payload.rows, threshold=payload.threshold
        )
    except ModelValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelNotLoadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    latency_ms = round((time.perf_counter() - start) * 1000, 3)
    items = [PredictionItem(**item) for item in results]
    high_risk_count = sum(1 for item in results if item["positive_probability"] >= payload.threshold)
    avg_pos = round(
        sum(item["positive_probability"] for item in results) / len(results), 4
    )

    telemetry.record_prediction(
        source="/predict/batch",
        label=f"{high_risk_count}/{len(items)} high-risk",
        probability=avg_pos,
        latency_ms=latency_ms,
        row_count=len(items),
    )
    return BatchPredictResponse(
        predictions=items,
        count=len(items),
        high_risk_count=high_risk_count,
        avg_positive_probability=avg_pos,
        model_version=model_service.version,
        threshold=payload.threshold,
        latency_ms=latency_ms,
    )


# --- Telemetry, History & Ops Endpoints ---

@app.get("/api/telemetry", tags=["ops"])
def get_telemetry(
    telemetry: Annotated[TelemetryStore, Depends(_get_telemetry)],
) -> dict[str, Any]:
    """Return live latency percentiles (p50/p95/p99), status breakdown, and recent requests."""
    return telemetry.summary()


@app.delete("/api/telemetry", tags=["ops"])
def clear_telemetry(
    telemetry: Annotated[TelemetryStore, Depends(_get_telemetry)],
) -> dict[str, str]:
    """Reset in-memory telemetry counters and logs."""
    telemetry.reset()
    return {"status": "cleared"}


@app.get("/api/history", tags=["ops"])
def get_prediction_history(
    telemetry: Annotated[TelemetryStore, Depends(_get_telemetry)],
    limit: Annotated[int, Query(ge=1, le=120)] = 40,
) -> dict[str, Any]:
    """Return recent prediction audit entries."""
    items = telemetry.history(limit=limit)
    return {"items": items, "count": len(items)}


@app.get("/metrics", response_class=PlainTextResponse, tags=["ops"])
def prometheus_metrics(
    model_service: Annotated[ModelService, Depends(_get_model_service)],
    telemetry: Annotated[TelemetryStore, Depends(_get_telemetry)],
) -> str:
    """Expose Prometheus-compatible plain-text operational metrics."""
    return telemetry.prometheus_text(
        model_version=model_service.version,
        model_loaded=model_service.is_loaded,
    )


@app.get("/ops/config", tags=["ops"])
def ops_config(
    settings: Annotated[Settings, Depends(get_settings)],
    model_service: Annotated[ModelService, Depends(_get_model_service)],
    telemetry: Annotated[TelemetryStore, Depends(_get_telemetry)],
) -> dict[str, Any]:
    """Return redacted runtime environment configuration and platform metadata."""
    return {
        "app_name": settings.app_name,
        "app_env": settings.app_env,
        "model_path": settings.model_path,
        "model_loaded": model_service.is_loaded,
        "model_version": model_service.version,
        "feature_count": model_service.expected_features,
        "api_key_enabled": bool(settings.api_key),
        "log_level": settings.log_level,
        "max_batch_size": settings.max_batch_size,
        "uptime_seconds": telemetry.uptime_seconds,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
    }
