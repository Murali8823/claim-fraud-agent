"""Tests for the InvestigationPlanner module."""

import pytest

from agents.investigation_planner import InvestigationPlan, InvestigationPlanner
from core.exceptions import InvestigationPlannerError


class TestInvestigationPlanner:
    """Test suite for InvestigationPlanner."""

    @pytest.fixture
    def planner(self) -> InvestigationPlanner:
        """Fixture to provide an InvestigationPlanner instance."""
        return InvestigationPlanner()

    def test_plan_investigation_low_risk(
        self, planner: InvestigationPlanner
    ) -> None:
        """Test planning for a low risk claim."""
        plan = planner.plan_investigation("C123", 0.15, "LOW")
        assert isinstance(plan, InvestigationPlan)
        assert plan.claim_id == "C123"
        assert plan.risk_score == 0.15
        assert plan.risk_level == "LOW"
        assert not plan.should_call_llm
        assert plan.route == "APPROVE"
        assert len(plan.suggested_tasks) == 2
        assert "approve" in plan.suggested_tasks[0].lower()

    def test_plan_investigation_medium_high_risk(
        self, planner: InvestigationPlanner
    ) -> None:
        """Test planning for medium and high risk claims."""
        # Medium risk
        plan_med = planner.plan_investigation("C456", 0.45, "MEDIUM")
        assert plan_med.should_call_llm
        assert plan_med.route == "REVIEW"
        assert any("adjuster" in t.lower() for t in plan_med.suggested_tasks)

        # High risk
        plan_high = planner.plan_investigation("C789", 0.75, "HIGH")
        assert plan_high.should_call_llm
        assert plan_high.route == "REVIEW"
        assert any("llm" in t.lower() for t in plan_high.suggested_tasks)

    def test_plan_investigation_critical_risk(
        self, planner: InvestigationPlanner
    ) -> None:
        """Test planning for a critical risk claim."""
        plan = planner.plan_investigation("C999", 0.85, "CRITICAL")
        assert plan.should_call_llm
        assert plan.route == "ESCALATE"
        assert len(plan.suggested_tasks) == 5
        assert any("freeze" in t.lower() for t in plan.suggested_tasks)
        assert any("siu" in t.lower() for t in plan.suggested_tasks)

    def test_invalid_risk_score_raises(self, planner: InvestigationPlanner) -> None:
        """Test that invalid risk scores raise InvestigationPlannerError."""
        with pytest.raises(InvestigationPlannerError):
            planner.plan_investigation("C000", -0.1, "LOW")

        with pytest.raises(InvestigationPlannerError):
            planner.plan_investigation("C000", 1.5, "HIGH")

    def test_execute_interface(self, planner: InvestigationPlanner) -> None:
        """Test that execute performs identically to plan_investigation."""
        plan_direct = planner.plan_investigation("C123", 0.5, "MEDIUM")
        plan_execute = planner.execute("C123", 0.5, "MEDIUM")
        assert plan_direct.route == plan_execute.route
        assert plan_direct.should_call_llm == plan_execute.should_call_llm
        assert plan_direct.suggested_tasks == plan_execute.suggested_tasks
