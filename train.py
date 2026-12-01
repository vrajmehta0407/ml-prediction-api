"""Train and serialize the Predictify 32-feature classification model."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_OUTPUT_PATH = Path("models/model_v1.joblib")
MODEL_VERSION = "v2.0"
CLASS_NAMES = ["Low Risk", "High Risk"]
N_SAMPLES = 12000
RANDOM_STATE = 42

# 32 domain-engineered SaaS retention & risk features grouped into 5 pillars.
FEATURE_CATALOG: list[dict[str, Any]] = [
    # Engagement (7)
    {"name": "monthly_logins", "label": "Monthly Logins", "group": "Engagement", "min": 0.0, "max": 120.0, "step": 1.0, "default": 28.0, "description": "Total workspace logins in the last 30 days."},
    {"name": "weekly_active_days", "label": "Weekly Active Days", "group": "Engagement", "min": 0.0, "max": 7.0, "step": 0.1, "default": 4.5, "description": "Average active days per week."},
    {"name": "avg_session_minutes", "label": "Avg Session (min)", "group": "Engagement", "min": 1.0, "max": 180.0, "step": 1.0, "default": 26.0, "description": "Average session duration in minutes."},
    {"name": "feature_adoption_rate", "label": "Feature Adoption (%)", "group": "Engagement", "min": 0.0, "max": 100.0, "step": 1.0, "default": 64.0, "description": "Percentage of core features used in 30 days."},
    {"name": "api_calls_30d", "label": "API Calls (30d)", "group": "Engagement", "min": 0.0, "max": 50000.0, "step": 50.0, "default": 4200.0, "description": "Outbound API requests made over 30 days."},
    {"name": "dashboard_views_30d", "label": "Dashboard Views (30d)", "group": "Engagement", "min": 0.0, "max": 500.0, "step": 1.0, "default": 72.0, "description": "Analytics dashboard page loads in 30 days."},
    {"name": "mobile_sessions_pct", "label": "Mobile Sessions (%)", "group": "Engagement", "min": 0.0, "max": 100.0, "step": 1.0, "default": 22.0, "description": "Share of sessions originating from mobile."},
    # Usage & Volume (7)
    {"name": "storage_used_gb", "label": "Storage Used (GB)", "group": "Usage", "min": 0.0, "max": 500.0, "step": 0.5, "default": 42.0, "description": "Active workspace storage footprint in GB."},
    {"name": "projects_created", "label": "Projects Created", "group": "Usage", "min": 0.0, "max": 100.0, "step": 1.0, "default": 9.0, "description": "Active projects in the account."},
    {"name": "workflows_active", "label": "Active Workflows", "group": "Usage", "min": 0.0, "max": 50.0, "step": 1.0, "default": 6.0, "description": "Scheduled or triggered automations running."},
    {"name": "exports_count_30d", "label": "Exports (30d)", "group": "Usage", "min": 0.0, "max": 200.0, "step": 1.0, "default": 18.0, "description": "Reports and CSV exports in the past 30 days."},
    {"name": "integrations_connected", "label": "Integrations", "group": "Usage", "min": 0.0, "max": 25.0, "step": 1.0, "default": 4.0, "description": "Connected third-party apps and webhooks."},
    {"name": "team_seats_used", "label": "Active Seats", "group": "Usage", "min": 1.0, "max": 250.0, "step": 1.0, "default": 12.0, "description": "Provisioned seats with recent activity."},
    {"name": "seat_utilization_pct", "label": "Seat Utilization (%)", "group": "Usage", "min": 0.0, "max": 100.0, "step": 1.0, "default": 78.0, "description": "Percentage of purchased seats actively used."},
    # Billing & Revenue (6)
    {"name": "mrr_usd", "label": "MRR (USD)", "group": "Billing", "min": 19.0, "max": 5000.0, "step": 10.0, "default": 299.0, "description": "Monthly recurring revenue in US dollars."},
    {"name": "plan_tier_score", "label": "Plan Tier (1-4)", "group": "Billing", "min": 1.0, "max": 4.0, "step": 1.0, "default": 3.0, "description": "1=Starter, 2=Growth, 3=Pro, 4=Enterprise."},
    {"name": "billing_tenure_months", "label": "Tenure (months)", "group": "Billing", "min": 1.0, "max": 72.0, "step": 1.0, "default": 18.0, "description": "Months since first paid invoice."},
    {"name": "payment_failures_90d", "label": "Payment Failures (90d)", "group": "Billing", "min": 0.0, "max": 10.0, "step": 1.0, "default": 0.0, "description": "Failed charge attempts in the last 90 days."},
    {"name": "discount_pct", "label": "Discount (%)", "group": "Billing", "min": 0.0, "max": 60.0, "step": 1.0, "default": 10.0, "description": "Active promotional or annual discount."},
    {"name": "upgrade_clicks_30d", "label": "Upgrade Intent Clicks", "group": "Billing", "min": 0.0, "max": 20.0, "step": 1.0, "default": 2.0, "description": "Visits to plan upgrade or add-on pages."},
    # Support & Sentiment (6)
    {"name": "support_tickets_30d", "label": "Support Tickets (30d)", "group": "Support", "min": 0.0, "max": 30.0, "step": 1.0, "default": 1.0, "description": "Support conversations opened in 30 days."},
    {"name": "urgent_tickets_90d", "label": "Urgent Tickets (90d)", "group": "Support", "min": 0.0, "max": 15.0, "step": 1.0, "default": 0.0, "description": "High-severity escalations in 90 days."},
    {"name": "avg_ticket_resolution_hrs", "label": "Resolution Time (hrs)", "group": "Support", "min": 0.5, "max": 96.0, "step": 0.5, "default": 6.0, "description": "Mean hours to close support tickets."},
    {"name": "nps_score", "label": "NPS Score (-100..100)", "group": "Support", "min": -100.0, "max": 100.0, "step": 1.0, "default": 42.0, "description": "Latest Net Promoter Score response."},
    {"name": "csat_score", "label": "CSAT (1-5)", "group": "Support", "min": 1.0, "max": 5.0, "step": 0.1, "default": 4.4, "description": "Average support satisfaction rating."},
    {"name": "docs_searches_30d", "label": "Docs Searches (30d)", "group": "Support", "min": 0.0, "max": 100.0, "step": 1.0, "default": 8.0, "description": "Help center queries in the last 30 days."},
    # Account & Risk Signals (6)
    {"name": "days_since_last_login", "label": "Days Since Login", "group": "Account", "min": 0.0, "max": 90.0, "step": 1.0, "default": 2.0, "description": "Calendar days since most recent user login."},
    {"name": "login_trend_pct", "label": "Login Trend (%)", "group": "Account", "min": -90.0, "max": 150.0, "step": 1.0, "default": 12.0, "description": "Month-over-month change in login volume."},
    {"name": "usage_drop_pct", "label": "Usage Drop (%)", "group": "Account", "min": -50.0, "max": 100.0, "step": 1.0, "default": 4.0, "description": "Peak-to-current drop in core activity."},
    {"name": "admin_count", "label": "Admin Users", "group": "Account", "min": 1.0, "max": 20.0, "step": 1.0, "default": 3.0, "description": "Number of active workspace administrators."},
    {"name": "sso_enabled", "label": "SSO Enabled (0/1)", "group": "Account", "min": 0.0, "max": 1.0, "step": 1.0, "default": 1.0, "description": "Whether SAML/OIDC single sign-on is active."},
    {"name": "contract_days_remaining", "label": "Renewal Days Left", "group": "Account", "min": 0.0, "max": 365.0, "step": 1.0, "default": 145.0, "description": "Days remaining before renewal date."},
]

FEATURE_NAMES = [spec["name"] for spec in FEATURE_CATALOG]


def _generate_synthetic_dataset(n_samples: int, seed: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic correlated 32-feature SaaS churn risk observations."""
    rng = np.random.default_rng(seed)
    latent_health = rng.normal(0.0, 1.0, size=n_samples)

    cols: list[np.ndarray] = []
    for spec in FEATURE_CATALOG:
        lo, hi = float(spec["min"]), float(spec["max"])
        mid = float(spec["default"])
        span = max(hi - lo, 1.0)

        # Positive drivers of retention vs churn risk drivers
        if spec["name"] in {
            "payment_failures_90d",
            "support_tickets_30d",
            "urgent_tickets_90d",
            "avg_ticket_resolution_hrs",
            "days_since_last_login",
            "usage_drop_pct",
        }:
            sign = -1.0
        elif spec["name"] in {
            "monthly_logins",
            "weekly_active_days",
            "feature_adoption_rate",
            "workflows_active",
            "integrations_connected",
            "seat_utilization_pct",
            "billing_tenure_months",
            "nps_score",
            "csat_score",
            "login_trend_pct",
            "sso_enabled",
        }:
            sign = 1.0
        else:
            sign = 0.35

        noise = rng.normal(0.0, span * 0.16, size=n_samples)
        raw = mid + sign * latent_health * (span * 0.18) + noise
        if spec["step"] >= 1.0:
            raw = np.round(raw)
        clipped = np.clip(raw, lo, hi)
        cols.append(clipped)

    X = np.column_stack(cols).astype(np.float64)

    # Compute risk logit from key operational signals + nonlinear interaction
    idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    logit = (
        0.11 * X[:, idx["days_since_last_login"]]
        + 0.045 * X[:, idx["usage_drop_pct"]]
        + 0.65 * X[:, idx["payment_failures_90d"]]
        + 0.55 * X[:, idx["urgent_tickets_90d"]]
        + 0.18 * X[:, idx["support_tickets_30d"]]
        + 0.03 * X[:, idx["avg_ticket_resolution_hrs"]]
        - 0.05 * X[:, idx["monthly_logins"]]
        - 0.35 * X[:, idx["weekly_active_days"]]
        - 0.03 * X[:, idx["feature_adoption_rate"]]
        - 0.20 * X[:, idx["integrations_connected"]]
        - 0.025 * X[:, idx["seat_utilization_pct"]]
        - 0.04 * X[:, idx["billing_tenure_months"]]
        - 0.025 * X[:, idx["nps_score"]]
        - 0.55 * X[:, idx["csat_score"]]
        - 0.02 * X[:, idx["login_trend_pct"]]
        - 0.90 * X[:, idx["sso_enabled"]]
        + 3.6
    )
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
    y = rng.binomial(1, prob).astype(int)
    return X, y


def _build_presets() -> dict[str, list[float]]:
    """Construct three distinct persona vectors matching FEATURE_CATALOG order."""
    low_risk_overrides = {
        "monthly_logins": 54.0,
        "weekly_active_days": 5.8,
        "avg_session_minutes": 42.0,
        "feature_adoption_rate": 84.0,
        "api_calls_30d": 14500.0,
        "dashboard_views_30d": 135.0,
        "storage_used_gb": 115.0,
        "projects_created": 18.0,
        "workflows_active": 14.0,
        "integrations_connected": 8.0,
        "team_seats_used": 26.0,
        "seat_utilization_pct": 91.0,
        "mrr_usd": 899.0,
        "plan_tier_score": 4.0,
        "billing_tenure_months": 32.0,
        "payment_failures_90d": 0.0,
        "support_tickets_30d": 1.0,
        "urgent_tickets_90d": 0.0,
        "avg_ticket_resolution_hrs": 3.5,
        "nps_score": 72.0,
        "csat_score": 4.8,
        "days_since_last_login": 0.0,
        "login_trend_pct": 24.0,
        "usage_drop_pct": -8.0,
        "sso_enabled": 1.0,
        "contract_days_remaining": 240.0,
    }
    borderline_overrides = {
        "monthly_logins": 14.0,
        "weekly_active_days": 2.6,
        "avg_session_minutes": 18.0,
        "feature_adoption_rate": 46.0,
        "api_calls_30d": 1200.0,
        "workflows_active": 3.0,
        "integrations_connected": 2.0,
        "seat_utilization_pct": 52.0,
        "mrr_usd": 199.0,
        "plan_tier_score": 2.0,
        "billing_tenure_months": 9.0,
        "payment_failures_90d": 1.0,
        "support_tickets_30d": 4.0,
        "urgent_tickets_90d": 1.0,
        "avg_ticket_resolution_hrs": 18.0,
        "nps_score": 10.0,
        "csat_score": 3.5,
        "days_since_last_login": 9.0,
        "login_trend_pct": -14.0,
        "usage_drop_pct": 28.0,
        "sso_enabled": 0.0,
        "contract_days_remaining": 38.0,
    }
    high_risk_overrides = {
        "monthly_logins": 3.0,
        "weekly_active_days": 0.7,
        "avg_session_minutes": 6.0,
        "feature_adoption_rate": 16.0,
        "api_calls_30d": 90.0,
        "dashboard_views_30d": 6.0,
        "projects_created": 2.0,
        "workflows_active": 0.0,
        "exports_count_30d": 2.0,
        "integrations_connected": 0.0,
        "team_seats_used": 2.0,
        "seat_utilization_pct": 20.0,
        "mrr_usd": 99.0,
        "plan_tier_score": 1.0,
        "billing_tenure_months": 3.0,
        "payment_failures_90d": 3.0,
        "support_tickets_30d": 9.0,
        "urgent_tickets_90d": 3.0,
        "avg_ticket_resolution_hrs": 48.0,
        "nps_score": -45.0,
        "csat_score": 2.1,
        "days_since_last_login": 34.0,
        "login_trend_pct": -62.0,
        "usage_drop_pct": 74.0,
        "admin_count": 1.0,
        "sso_enabled": 0.0,
        "contract_days_remaining": 11.0,
    }

    def _apply(overrides: dict[str, float]) -> list[float]:
        return [float(overrides.get(s["name"], s["default"])) for s in FEATURE_CATALOG]

    return {
        "low_risk": _apply(low_risk_overrides),
        "borderline": _apply(borderline_overrides),
        "high_risk": _apply(high_risk_overrides),
    }


def train_and_save(output_path: Path = MODEL_OUTPUT_PATH) -> dict[str, Any]:
    """Train the 32-feature RandomForest pipeline and save bundle with rich metadata."""
    X, y = _generate_synthetic_dataset(N_SAMPLES, RANDOM_STATE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=12,
                    min_samples_leaf=4,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred).tolist()

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": cm,
        "positive_rate": round(float(np.mean(y)), 4),
    }

    classifier = pipeline.named_steps["classifier"]
    importances_raw = classifier.feature_importances_
    means = np.mean(X_train, axis=0)
    stds = np.std(X_train, axis=0)

    feature_specs: list[dict[str, Any]] = []
    feature_importances: list[dict[str, Any]] = []
    for idx, spec in enumerate(FEATURE_CATALOG):
        enriched = {
            **spec,
            "mean": round(float(means[idx]), 3),
            "std": round(float(stds[idx]), 3),
        }
        feature_specs.append(enriched)
        feature_importances.append(
            {
                "name": spec["name"],
                "label": spec["label"],
                "group": spec["group"],
                "importance": round(float(importances_raw[idx]), 5),
            }
        )

    feature_importances.sort(key=lambda item: item["importance"], reverse=True)

    bundle: dict[str, Any] = {
        "model": pipeline,
        "model_version": MODEL_VERSION,
        "algorithm": "RandomForestClassifier (32-feature Churn & Risk)",
        "metrics": metrics,
        "features": FEATURE_NAMES,
        "feature_specs": feature_specs,
        "feature_importances": feature_importances,
        "presets": _build_presets(),
        "classes": CLASS_NAMES,
        "n_samples": N_SAMPLES,
        "trained_at": datetime.now(UTC).isoformat(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)
    return bundle


if __name__ == "__main__":
    saved = train_and_save()
    m = saved["metrics"]
    print(
        f"Saved {MODEL_OUTPUT_PATH} ({saved['model_version']}) | "
        f"features={len(saved['features'])} | accuracy={m['accuracy']} | "
        f"f1={m['f1']} | roc_auc={m['roc_auc']}"
    )
