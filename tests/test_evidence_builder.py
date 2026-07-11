"""Tests for the EvidenceBuilder module."""

import pandas as pd
import pytest

from core.evidence_builder import EvidenceBuilder
from core.exceptions import EvidenceBuilderError


class TestEvidenceBuilder:
    """Test suite for EvidenceBuilder."""

    @pytest.fixture
    def builder(self) -> EvidenceBuilder:
        """Fixture to provide an EvidenceBuilder instance."""
        return EvidenceBuilder()

    def test_check_premium_ratio(self, builder: EvidenceBuilder) -> None:
        """Test claim-to-premium ratio check."""
        features = pd.Series({"claim_to_premium_ratio": 10.5})
        evidence = builder._check_premium_ratio(features)
        assert evidence is not None
        assert "10.5x" in evidence

        features_normal = pd.Series({"claim_to_premium_ratio": 1.2})
        assert builder._check_premium_ratio(features_normal) is None

    def test_check_reporting_delay(self, builder: EvidenceBuilder) -> None:
        """Test reporting delay checks."""
        # Long delay
        features = pd.Series({"days_loss_to_report": 45})
        evidence = builder._check_reporting_delay(features)
        assert "unusually long" in evidence
        assert "45 days" in evidence

        # Negative delay (anomaly)
        features_neg = pd.Series({"days_loss_to_report": -5})
        evidence_neg = builder._check_reporting_delay(features_neg)
        assert "reported" in evidence_neg
        assert "5 days" in evidence_neg

        # Normal delay
        features_normal = pd.Series({"days_loss_to_report": 2})
        assert builder._check_reporting_delay(features_normal) is None

    def test_check_policy_loss_timeline(self, builder: EvidenceBuilder) -> None:
        """Test policy inception to loss timeline checks."""
        # Suspiciously fast claim
        features = pd.Series({"days_policy_to_loss": 15})
        evidence = builder._check_policy_loss_timeline(features)
        assert "only 15 days after policy inception" in evidence

        # Negative delay (anomaly)
        features_neg = pd.Series({"days_policy_to_loss": -2})
        evidence_neg = builder._check_policy_loss_timeline(features_neg)
        assert "Loss occurred 2 days before" in evidence_neg

        # Normal timeline
        features_normal = pd.Series({"days_policy_to_loss": 120})
        assert builder._check_policy_loss_timeline(features_normal) is None

    def test_check_vendor_activity(self, builder: EvidenceBuilder) -> None:
        """Test vendor claim volume checks."""
        features = pd.Series({"vendor_claim_count": 25})
        claim_row = pd.Series({"VENDOR_ID": "V123"})
        evidence = builder._check_vendor_activity(features, claim_row)
        assert "vendor" in evidence.lower()
        assert "25" in evidence
        assert "V123" in evidence

        features_normal = pd.Series({"vendor_claim_count": 5})
        assert builder._check_vendor_activity(features_normal, claim_row) is None

    def test_check_agent_activity(self, builder: EvidenceBuilder) -> None:
        """Test agent claim volume checks."""
        features = pd.Series({"agent_claim_count": 15})
        claim_row = pd.Series({"AGENT_ID": "A987"})
        evidence = builder._check_agent_activity(features, claim_row)
        assert "agent" in evidence.lower()
        assert "15" in evidence
        assert "A987" in evidence

        features_normal = pd.Series({"agent_claim_count": 2})
        assert builder._check_agent_activity(features_normal, claim_row) is None

    def test_check_incident_hour(self, builder: EvidenceBuilder) -> None:
        """Test late-night incident timing checks."""
        features = pd.Series({"incident_hour": 3})
        evidence = builder._check_incident_hour(features)
        assert "late at night" in evidence
        assert "03:00" in evidence

        features_normal = pd.Series({"incident_hour": 14})
        assert builder._check_incident_hour(features_normal) is None

    def test_check_police_report_need(self, builder: EvidenceBuilder) -> None:
        """Test missing police report checks."""
        # Major Loss, no police report -> flag
        claim_row = pd.Series(
            {"INCIDENT_SEVERITY": "Major Loss", "POLICE_REPORT_AVAILABLE": "N"}
        )
        evidence = builder._check_police_report_need(claim_row)
        assert "no police report" in evidence.lower()

        # Minor Loss, no police report -> okay
        claim_row_minor = pd.Series(
            {"INCIDENT_SEVERITY": "Minor Loss", "POLICE_REPORT_AVAILABLE": "N"}
        )
        assert builder._check_police_report_need(claim_row_minor) is None

        # Major Loss, police report present -> okay
        claim_row_police = pd.Series(
            {"INCIDENT_SEVERITY": "Major Loss", "POLICE_REPORT_AVAILABLE": "Y"}
        )
        assert builder._check_police_report_need(claim_row_police) is None

    def test_build_evidence_integration(self, builder: EvidenceBuilder) -> None:
        """Test that build_evidence aggregates all flags correctly."""
        claim_row = pd.Series(
            {
                "VENDOR_ID": "V123",
                "AGENT_ID": "A987",
                "INCIDENT_SEVERITY": "Major Loss",
                "POLICE_REPORT_AVAILABLE": "N",
            }
        )
        features = pd.Series(
            {
                "claim_to_premium_ratio": 15.0,
                "days_loss_to_report": 45,
                "days_policy_to_loss": 10,
                "vendor_claim_count": 25,
                "agent_claim_count": 15,
                "incident_hour": 2,
            }
        )

        evidence = builder.build_evidence(claim_row, features)
        assert len(evidence) == 7

        # Check key phrases in generated list
        assert any("exceeds premium by 15.0x" in ev for ev in evidence)
        assert any("45 days" in ev for ev in evidence)
        assert any("10 days after policy inception" in ev for ev in evidence)
        assert any("25 claims" in ev for ev in evidence)
        assert any("15 claims" in ev for ev in evidence)
        assert any("late at night" in ev for ev in evidence)
        assert any("no police report" in ev.lower() for ev in evidence)

    def test_execute_implements_interface(self, builder: EvidenceBuilder) -> None:
        """Test that execute is callable and returns identical results."""
        claim_row = pd.Series(
            {
                "VENDOR_ID": "V123",
                "AGENT_ID": "A987",
                "INCIDENT_SEVERITY": "Minor Loss",
                "POLICE_REPORT_AVAILABLE": "Y",
            }
        )
        features = pd.Series(
            {
                "claim_to_premium_ratio": 1.0,
                "days_loss_to_report": 5,
                "days_policy_to_loss": 100,
                "vendor_claim_count": 2,
                "agent_claim_count": 2,
                "incident_hour": 12,
            }
        )

        evidence_direct = builder.build_evidence(claim_row, features)
        evidence_execute = builder.execute(claim_row, features)
        assert evidence_direct == evidence_execute
