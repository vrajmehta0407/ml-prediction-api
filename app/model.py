"""Model loading, inference, sensitivity analysis, and sampling wrapper for Predictify."""

import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np


class ModelValidationError(ValueError):
    """Raised when input dimensions or feature names do not match the loaded model."""


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is attempted before a model is loaded."""


def _risk_tier(positive_prob: float) -> str:
    if positive_prob >= 0.7:
        return "high"
    if positive_prob >= 0.35:
        return "medium"
    return "low"


class ModelService:
    """In-memory wrapper around a serialized scikit-learn model bundle."""

    def __init__(self) -> None:
        self._estimator: Any = None
        self._metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self._estimator is not None

    @property
    def version(self) -> str:
        return str(self._metadata.get("model_version", "unknown"))

    @property
    def expected_features(self) -> int:
        return len(self._metadata.get("features", []))

    def load(self, model_path: str | Path) -> None:
        """Load serialized model bundle from disk into memory."""
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found at: {path}")

        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or "model" not in bundle:
            raise ValueError("Invalid model artifact format; expected dict with 'model' key")

        self._estimator = bundle["model"]
        self._metadata = {
            "model_version": bundle.get("model_version", "v1.0"),
            "algorithm": bundle.get("algorithm", type(self._estimator).__name__),
            "metrics": bundle.get("metrics", {}),
            "features": list(bundle.get("features", [])),
            "feature_specs": list(bundle.get("feature_specs", [])),
            "feature_importances": list(bundle.get("feature_importances", [])),
            "presets": dict(bundle.get("presets", {})),
            "classes": list(bundle.get("classes", [])),
            "n_samples": int(bundle.get("n_samples", 0)),
            "trained_at": str(bundle.get("trained_at", "")),
        }

    def get_info(self) -> dict[str, Any]:
        """Return full model card metadata."""
        if not self.is_loaded:
            raise ModelNotLoadedError("Model is not loaded in memory")
        return dict(self._metadata)

    def _validate_rows(self, rows: list[list[float]]) -> np.ndarray:
        if not self.is_loaded:
            raise ModelNotLoadedError("Model is not loaded in memory")

        expected = self.expected_features
        feature_names = self._metadata.get("features", [])
        for idx, row in enumerate(rows):
            if expected and len(row) != expected:
                preview = ", ".join(feature_names[:5])
                suffix = "..." if len(feature_names) > 5 else ""
                raise ModelValidationError(
                    f"Row {idx} has {len(row)} features; expected {expected} ({preview}{suffix})"
                )
        return np.asarray(rows, dtype=np.float64)

    def map_named_features(self, features_map: dict[str, float]) -> list[float]:
        """Convert a {feature_name: value} dictionary to an ordered vector."""
        if not self.is_loaded:
            raise ModelNotLoadedError("Model is not loaded in memory")
        expected_names: list[str] = self._metadata.get("features", [])
        missing = [name for name in expected_names if name not in features_map]
        if missing:
            raise ModelValidationError(
                f"Missing {len(missing)} required feature(s): {', '.join(missing[:6])}"
            )
        extra = [name for name in features_map if name not in expected_names]
        if extra:
            raise ModelValidationError(
                f"Unknown feature name(s): {', '.join(extra[:6])}"
            )
        return [float(features_map[name]) for name in expected_names]

    def predict_batch_rich(
        self, rows: list[list[float]], threshold: float = 0.5
    ) -> list[dict[str, Any]]:
        """Run inference and return label, confidence, positive_probability, and class map."""
        matrix = self._validate_rows(rows)
        class_names = self._metadata.get("classes", ["class 0", "class 1"])
        neg_label = str(class_names[0]) if len(class_names) > 0 else "class 0"
        pos_label = str(class_names[1]) if len(class_names) > 1 else "class 1"

        if hasattr(self._estimator, "predict_proba"):
            probs = self._estimator.predict_proba(matrix)
            results: list[dict[str, Any]] = []
            for row_probs in probs:
                if len(row_probs) == 2:
                    neg_prob = float(row_probs[0])
                    pos_prob = float(row_probs[1])
                    is_pos = pos_prob >= threshold
                    label = pos_label if is_pos else neg_label
                    confidence = pos_prob if is_pos else neg_prob
                    results.append(
                        {
                            "label": label,
                            "probability": round(confidence, 4),
                            "positive_probability": round(pos_prob, 4),
                            "risk_tier": _risk_tier(pos_prob),
                            "class_probabilities": {
                                neg_label: round(neg_prob, 4),
                                pos_label: round(pos_prob, 4),
                            },
                        }
                    )
                else:
                    cls_idx = int(np.argmax(row_probs))
                    conf = float(row_probs[cls_idx])
                    label = (
                        str(class_names[cls_idx])
                        if cls_idx < len(class_names)
                        else f"class {cls_idx}"
                    )
                    cls_map = {
                        (str(class_names[i]) if i < len(class_names) else f"class {i}"): round(
                            float(p), 4
                        )
                        for i, p in enumerate(row_probs)
                    }
                    results.append(
                        {
                            "label": label,
                            "probability": round(conf, 4),
                            "positive_probability": round(conf, 4),
                            "risk_tier": _risk_tier(conf),
                            "class_probabilities": cls_map,
                        }
                    )
            return results

        preds = self._estimator.predict(matrix)
        fallback_results: list[dict[str, Any]] = []
        for pred in preds:
            idx = int(pred)
            label = str(class_names[idx]) if idx < len(class_names) else f"class {idx}"
            pos_prob = 1.0 if idx == 1 else 0.0
            fallback_results.append(
                {
                    "label": label,
                    "probability": 1.0,
                    "positive_probability": pos_prob,
                    "risk_tier": _risk_tier(pos_prob),
                    "class_probabilities": {label: 1.0},
                }
            )
        return fallback_results

    def predict_batch(
        self, rows: list[list[float]], threshold: float = 0.5
    ) -> list[tuple[str, float]]:
        """Run inference and return (label, probability) tuples."""
        return [
            (item["label"], item["probability"])
            for item in self.predict_batch_rich(rows, threshold=threshold)
        ]

    def predict_one_rich(
        self, features: list[float], threshold: float = 0.5
    ) -> dict[str, Any]:
        """Run inference on a single vector and return rich metadata."""
        return self.predict_batch_rich([features], threshold=threshold)[0]

    def predict_one(self, features: list[float]) -> tuple[str, float]:
        """Run inference on a single feature vector."""
        return self.predict_batch([features])[0]

    def sensitivity_curve(
        self,
        base_features: list[float],
        feature_name: str,
        steps: int = 15,
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Sweep one feature across its min..max range and return predicted probabilities."""
        if not self.is_loaded:
            raise ModelNotLoadedError("Model is not loaded in memory")
        self._validate_rows([base_features])

        feature_names: list[str] = self._metadata.get("features", [])
        if feature_name not in feature_names:
            raise ModelValidationError(f"Unknown feature '{feature_name}'")

        col_idx = feature_names.index(feature_name)
        specs = self._metadata.get("feature_specs", [])
        spec = specs[col_idx] if col_idx < len(specs) else {}
        lo = float(spec.get("min", min(base_features[col_idx] - 1.0, 0.0)))
        hi = float(spec.get("max", max(base_features[col_idx] + 1.0, 1.0)))
        if hi <= lo:
            hi = lo + 1.0

        sweep_values = np.linspace(lo, hi, steps)
        rows: list[list[float]] = []
        for val in sweep_values:
            row = list(base_features)
            row[col_idx] = float(val)
            rows.append(row)

        predictions = self.predict_batch_rich(rows, threshold=threshold)
        points = [
            {
                "value": round(float(val), 3),
                "positive_probability": pred["positive_probability"],
                "label": pred["label"],
            }
            for val, pred in zip(sweep_values, predictions, strict=True)
        ]

        return {
            "feature_name": feature_name,
            "feature_label": str(spec.get("label", feature_name)),
            "group": str(spec.get("group", "General")),
            "min_value": lo,
            "max_value": hi,
            "points": points,
        }

    def sample_vector(self, preset: str = "random") -> dict[str, Any]:
        """Return a realistic preset or randomized feature vector."""
        if not self.is_loaded:
            raise ModelNotLoadedError("Model is not loaded in memory")

        presets = self._metadata.get("presets", {})
        if preset in presets:
            vector = list(presets[preset])
            return {"preset": preset, "features": vector}

        specs = self._metadata.get("feature_specs", [])
        if specs:
            vector = []
            for spec in specs:
                lo = float(spec.get("min", 0.0))
                hi = float(spec.get("max", 1.0))
                mean = float(spec.get("mean", (lo + hi) / 2))
                std = max(float(spec.get("std", (hi - lo) / 6)), 0.01)
                step = float(spec.get("step", 0.1))
                val = random.gauss(mean, std)
                if step >= 1.0:
                    val = round(val)
                else:
                    val = round(val, 2)
                vector.append(float(min(max(val, lo), hi)))
            return {"preset": "random", "features": vector}

        return {"preset": "random", "features": [0.0] * self.expected_features}
