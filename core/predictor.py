"""Prediction module wrapping the trained Isolation Forest model."""

import json
import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from core.tool import Tool
from core.exceptions import PredictionError


class Predictor(Tool):
    """Loads the trained Isolation Forest model and scaler, performs fraud prediction."""

    def __init__(self, model_dir: Path = Path("models")) -> None:
        """Initialise the Predictor.

        Args:
            model_dir: Path to the directory containing serialized models.
        """
        super().__init__()
        self._model_dir = Path(model_dir)
        self._model = None
        self._scaler = None
        self._feature_columns: list[str] = []
        self._logger = logging.getLogger(self.__class__.__name__)

        # Pre-calculated min and max decision scores from the global insurance dataset.
        # This allows deterministic normalization even for a single-claim input batch.
        self._min_decision_score = -0.08814629425955445
        self._max_decision_score = 0.13319811871424847

    def load_model(self) -> None:
        """Load the serialized Isolation Forest model, scaler, and feature schema from disk.

        Raises:
            PredictionError: If model, scaler, or schema files are missing or corrupt.
        """
        model_path = self._model_dir / "isolation_forest.joblib"
        scaler_path = self._model_dir / "scaler.joblib"
        schema_path = self._model_dir / "feature_schema.json"

        self._logger.info("Loading predictor assets from %s", self._model_dir)

        if not model_path.exists():
            raise PredictionError(f"Model file not found at: {model_path}")
        if not scaler_path.exists():
            raise PredictionError(f"Scaler file not found at: {scaler_path}")
        if not schema_path.exists():
            raise PredictionError(f"Feature schema file not found at: {schema_path}")

        try:
            # Load Feature Schema
            with schema_path.open("r", encoding="utf-8") as f:
                schema_data = json.load(f)
                self._feature_columns = schema_data.get("feature_columns", [])
            if not self._feature_columns:
                raise PredictionError("Loaded feature schema is empty or invalid.")

            # Load model and scaler
            self._model = joblib.load(model_path)
            self._scaler = joblib.load(scaler_path)

            self._logger.info(
                "Predictor assets loaded successfully. Expected features: %d",
                len(self._feature_columns),
            )
        except Exception as exc:
            raise PredictionError(f"Failed to load predictor assets: {exc}") from exc

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Run fraud prediction on the provided feature DataFrame.

        Applies the scaler, runs the Isolation Forest, normalizes the raw
        anomaly scores, and appends prediction and score columns.

        Args:
            features: DataFrame whose columns match the trained model's
                      feature schema.

        Returns:
            pd.DataFrame: A copy of the input DataFrame augmented with:
                          - 'prediction': 1 (anomaly) or 0 (normal)
                          - 'anomaly_score': normalized score (0.0–1.0)
                          - 'normalized_score': normalized score (0.0–1.0)
                          - 'raw_anomaly_score': raw decision function score

        Raises:
            PredictionError: If the model has not been loaded or prediction
                             encounters an error.
        """
        if self._model is None or self._scaler is None:
            raise PredictionError(
                "Model and scaler must be loaded before predicting. Call load_model()."
            )

        # Validate that all required features are present
        missing_cols = [col for col in self._feature_columns if col not in features.columns]
        if missing_cols:
            raise PredictionError(
                f"Input DataFrame is missing required features: {missing_cols}"
            )

        # Ensure feature columns are in the exact order the model expects
        features_ordered = features[self._feature_columns]

        try:
            # Scale features
            X_scaled = self._scaler.transform(features_ordered)

            # Predict anomaly: Isolation Forest returns -1 for anomaly, 1 for inlier
            raw_predictions = self._model.predict(X_scaled)
            # Map -1 (anomaly/fraud) -> 1, and 1 (inlier/normal) -> 0
            prediction = np.where(raw_predictions == -1, 1, 0)

            # Calculate raw decision function score (negative is anomalous, positive is normal)
            raw_scores = self._model.decision_function(X_scaled)

            # Normalize scores to [0.0, 1.0] where 1.0 is most anomalous
            normalized_scores = self._normalize_scores(raw_scores)

            # Create output DataFrame
            result_df = features.copy()
            result_df["prediction"] = prediction
            result_df["raw_anomaly_score"] = raw_scores
            result_df["anomaly_score"] = normalized_scores
            result_df["normalized_score"] = normalized_scores

            return result_df

        except Exception as exc:
            raise PredictionError(f"Prediction execution failed: {exc}") from exc

    def _normalize_scores(self, raw_scores: np.ndarray) -> np.ndarray:
        """Normalize raw Isolation Forest decision scores to the 0–1 range.

        Args:
            raw_scores: Raw decision function output from the Isolation Forest.

        Returns:
            np.ndarray: Scores scaled to [0.0, 1.0] where 1.0 is most anomalous.
        """
        span = self._max_decision_score - self._min_decision_score
        if span == 0:
            return np.zeros_like(raw_scores)

        # Inverse mapping: lower decision function -> higher normalized anomaly score
        normalized = (self._max_decision_score - raw_scores) / span
        return np.clip(normalized, 0.0, 1.0)

    def execute(self, features: pd.DataFrame) -> pd.DataFrame:
        """Execute prediction.

        Args:
            features: Feature DataFrame to run predictions on.

        Returns:
            pd.DataFrame: Output DataFrame with prediction columns.
        """
        return self.predict(features)
