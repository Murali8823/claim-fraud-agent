"""Tests for the ReportGenerator module."""

import json
from pathlib import Path
import pytest

from agents.fraud_agent import InvestigationResult
from reports.report_generator import ReportGenerationError, ReportGenerator


class TestReportGenerator:
    """Test suite for ReportGenerator."""

    @pytest.fixture
    def generator(self, tmp_path: Path) -> ReportGenerator:
        """Fixture to provide a ReportGenerator saving to a temporary directory."""
        return ReportGenerator(output_dir=tmp_path)

    @pytest.fixture
    def sample_investigation(self) -> InvestigationResult:
        """Fixture to provide a dummy InvestigationResult."""
        return InvestigationResult(
            claim_id="C123",
            customer_name="Jane Doe",
            risk_score=0.85,
            risk_level="CRITICAL",
            anomaly_score=0.9,
            evidence=["Claim ratio is 15.0x", "No police report filed"],
            recommendation="Immediate action required. Escalate to SIU.",
            agent_narrative="Investigator review reveals suspicious timeline.",
        )

    def test_generate_json_report(
        self,
        generator: ReportGenerator,
        sample_investigation: InvestigationResult,
    ) -> None:
        """Test generating a JSON-serialisable dictionary."""
        report = generator.generate_json_report(sample_investigation)

        assert isinstance(report, dict)
        assert report["claim_id"] == "C123"
        assert report["customer_name"] == "Jane Doe"
        assert report["risk_score"] == 0.85
        assert report["risk_level"] == "CRITICAL"
        assert report["evidence"] == ["Claim ratio is 15.0x", "No police report filed"]
        assert "timestamp" in report

    def test_generate_markdown_report(
        self,
        generator: ReportGenerator,
        sample_investigation: InvestigationResult,
    ) -> None:
        """Test generating a Markdown string."""
        report = generator.generate_markdown_report(sample_investigation)

        assert isinstance(report, str)
        assert "Fraud Investigation Report" in report
        assert "Jane Doe" in report
        assert "C123" in report
        assert "CRITICAL RISK" in report
        assert "SIU" in report

    def test_generate_batch_report(
        self,
        generator: ReportGenerator,
        sample_investigation: InvestigationResult,
    ) -> None:
        """Test generating a combined batch Markdown report."""
        sample_2 = InvestigationResult(
            claim_id="C456",
            customer_name="John Smith",
            risk_score=0.1,
            risk_level="LOW",
            anomaly_score=0.05,
            evidence=[],
            recommendation="Approved.",
            agent_narrative="Normal behavior.",
        )

        batch_report = generator.generate_batch_report(
            [sample_investigation, sample_2]
        )

        assert isinstance(batch_report, str)
        assert "Batch Claims Fraud Investigation Report" in batch_report
        assert "Total Claims Investigated**: 2" in batch_report
        assert "Jane Doe" in batch_report
        assert "John Smith" in batch_report
        assert "C456" in batch_report

    def test_save_report(self, generator: ReportGenerator) -> None:
        """Test saving report content to disk."""
        content = "# Case Report Details"
        filename = "test_case.md"

        path = generator.save_report(content, filename)

        assert path.exists()
        assert path.name == "test_case.md"
        assert path.read_text(encoding="utf-8") == content

    def test_invalid_investigation_raises(self, generator: ReportGenerator) -> None:
        """Test that invalid object types raise ReportGenerationError."""
        with pytest.raises(ReportGenerationError):
            generator.generate_json_report(object())

        with pytest.raises(ReportGenerationError):
            generator.generate_markdown_report("invalid string")
