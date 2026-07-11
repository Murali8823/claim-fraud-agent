"""Tests for the RiskEngine module."""

import pytest

from core.exceptions import RiskEngineError
from core.risk_engine import RiskAssessment, RiskEngine


class TestRiskEngine:
    """Test suite for RiskEngine."""

    @pytest.fixture
    def engine(self) -> RiskEngine:
        """Fixture to provide a RiskEngine instance."""
        return RiskEngine(anomaly_weight=0.6, rules_weight=0.4)

    def test_evaluate_returns_risk_assessment(self, engine: RiskEngine) -> None:
        """Test that evaluate returns a RiskAssessment dataclass."""
        anomaly_score = 0.5
        evidence = [
            "Claim amount exceeds premium by 10.5x.",
            "Incident occurred late at night (03:00)",
        ]
        assessment = engine.evaluate(anomaly_score, evidence)

        assert isinstance(assessment, RiskAssessment)
        assert assessment.anomaly_score == anomaly_score
        assert assessment.evidence == evidence
        assert 0.0 <= assessment.risk_score <= 1.0
        assert assessment.risk_level in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        assert isinstance(assessment.recommendation, str)

    def test_risk_level_thresholds(self, engine: RiskEngine) -> None:
        """Test that risk levels are assigned correctly based on score."""
        # Low risk (< 0.3)
        assert engine._determine_risk_level(0.1) == "LOW"
        assert engine._determine_risk_level(0.29) == "LOW"

        # Medium risk (< 0.6)
        assert engine._determine_risk_level(0.3) == "MEDIUM"
        assert engine._determine_risk_level(0.59) == "MEDIUM"

        # High risk (< 0.8)
        assert engine._determine_risk_level(0.6) == "HIGH"
        assert engine._determine_risk_level(0.79) == "HIGH"

        # Critical risk (>= 0.8)
        assert engine._determine_risk_level(0.8) == "CRITICAL"
        assert engine._determine_risk_level(0.95) == "CRITICAL"

    def test_rule_score_calculation(self, engine: RiskEngine) -> None:
        """Test rule scoring based on standard and critical evidence."""
        # No evidence
        assert engine._calculate_rule_score([]) == 0.0

        # Standard evidence only (0.2 each)
        assert pytest.approx(engine._calculate_rule_score(["Some warning"])) == 0.2
        assert (
            pytest.approx(engine._calculate_rule_score(["Warning 1", "Warning 2"]))
            == 0.4
        )

        # Critical anomaly (0.5 each)
        assert (
            pytest.approx(
                engine._calculate_rule_score(["Critical anomaly: reported early"])
            )
            == 0.5
        )
        assert (
            pytest.approx(
                engine._calculate_rule_score(
                    ["Critical anomaly 1", "Critical anomaly 2"]
                )
            )
            == 1.0
        )

        # Mixed and capped at 1.0
        mixed = [
            "Warning 1",
            "Critical anomaly: date mismatch",
            "Warning 2",
            "Warning 3",
        ]
        # 0.2 + 0.5 + 0.2 + 0.2 = 1.1 -> capped to 1.0
        assert pytest.approx(engine._calculate_rule_score(mixed)) == 1.0

    def test_risk_score_blending(self) -> None:
        """Test composite risk score calculations with custom weights."""
        # Test default weights: anomaly=0.6, rules=0.4
        engine = RiskEngine()
        anomaly_score = 0.5  # ML score
        # 2 standard evidence items -> rule score = 0.4
        evidence = ["Warning 1", "Warning 2"]
        assessment = engine.evaluate(anomaly_score, evidence)
        # Expected score: (0.5 * 0.6) + (0.4 * 0.4) = 0.3 + 0.16 = 0.46
        assert pytest.approx(assessment.risk_score) == 0.46

        # Test custom weights: anomaly=0.7, rules=0.3
        custom_engine = RiskEngine(anomaly_weight=0.7, rules_weight=0.3)
        assessment_custom = custom_engine.evaluate(anomaly_score, evidence)
        # Expected score: (0.5 * 0.7) + (0.4 * 0.3) = 0.35 + 0.12 = 0.47
        assert pytest.approx(assessment_custom.risk_score) == 0.47

    def test_invalid_anomaly_score_raises(self, engine: RiskEngine) -> None:
        """Test that out-of-bounds anomaly scores raise RiskEngineError."""
        with pytest.raises(RiskEngineError):
            engine.evaluate(-0.1, [])

        with pytest.raises(RiskEngineError):
            engine.evaluate(1.1, [])

    def test_execute_interface(self, engine: RiskEngine) -> None:
        """Test that the execute method runs the evaluate method correctly."""
        assessment_direct = engine.evaluate(0.5, ["Warning"])
        assessment_execute = engine.execute(0.5, ["Warning"])
        assert assessment_direct.risk_score == assessment_execute.risk_score
        assert assessment_direct.risk_level == assessment_execute.risk_level
