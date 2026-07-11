"""Tests for the Predictor module."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from core.data_loader import DataLoader
from core.exceptions import PredictionError
from core.feature_engineering import FeatureEngineer
from core.predictor import Predictor


class TestPredictor:
    """Test suite for Predictor."""

    @pytest.fixture
    def predictor(self) -> Predictor:
        """Fixture to provide a loaded Predictor instance."""
        p = Predictor(model_dir=Path("models"))
        p.load_model()
        return p

    @pytest.fixture
    def sample_features(self) -> pd.DataFrame:
        """Fixture to provide engineered features for testing."""
        loader = DataLoader(project_root=Path("."))
        df = loader.load_insurance_data()
        fe = FeatureEngineer(feature_schema_path=Path("models/feature_schema.json"))
        fe.load_schema()
        return fe.transform(df.head(5))

    def test_load_model(self, predictor: Predictor) -> None:
        """Test that model and scaler load without error."""
        assert predictor._model is not None
        assert predictor._scaler is not None
        assert len(predictor._feature_columns) > 0

    def test_predict_returns_scores(
        self, predictor: Predictor, sample_features: pd.DataFrame
    ) -> None:
        """Test that predict returns a DataFrame with anomaly_score."""
        result = predictor.predict(sample_features)

        # Check that expected columns are present
        assert "prediction" in result.columns
        assert "anomaly_score" in result.columns
        assert "normalized_score" in result.columns
        assert "raw_anomaly_score" in result.columns

        # Verify shapes and index preservation
        assert len(result) == len(sample_features)
        assert (result.index == sample_features.index).all()

    def test_score_normalization(
        self, predictor: Predictor, sample_features: pd.DataFrame
    ) -> None:
        """Test that scores are normalized to 0-1 range."""
        result = predictor.predict(sample_features)

        scores = result["normalized_score"].to_numpy()
        assert (scores >= 0.0).all()
        assert (scores <= 1.0).all()

        # Directly test the mapping for boundary values and clipping
        test_scores = np.array(
            [-0.08814629425955445, 0.0, 0.13319811871424847, -0.2, 0.2]
        )
        norm_scores = predictor._normalize_scores(test_scores)

        # min_decision maps to 1.0 (most anomalous)
        assert pytest.approx(norm_scores[0]) == 1.0
        # middle score
        assert 0.0 < norm_scores[1] < 1.0
        # max_decision maps to 0.0 (least anomalous)
        assert pytest.approx(norm_scores[2]) == 0.0
        # clipped to 1.0 (exceeds min_decision)
        assert norm_scores[3] == 1.0
        # clipped to 0.0 (exceeds max_decision)
        assert norm_scores[4] == 0.0

    def test_predict_before_load_raises(self) -> None:
        """Test that predicting before calling load_model raises PredictionError."""
        p = Predictor(model_dir=Path("models"))
        dummy_df = pd.DataFrame()
        with pytest.raises(PredictionError):
            p.predict(dummy_df)

    def test_invalid_features_raises(self, predictor: Predictor) -> None:
        """Test that prediction fails if required columns are missing."""
        invalid_features = pd.DataFrame({"some_random_column": [1, 2, 3]})
        with pytest.raises(PredictionError):
            predictor.predict(invalid_features)
