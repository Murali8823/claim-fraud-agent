"""Investigation planner module for determining investigation workflows and tasks."""

import logging
from dataclasses import dataclass

from core.tool import Tool
from core.exceptions import InvestigationPlannerError


@dataclass
class InvestigationPlan:
    """Represents the plan of action for investigating a claim."""

    claim_id: str
    risk_score: float
    risk_level: str
    should_call_llm: bool
    route: str  # 'APPROVE', 'REVIEW', 'ESCALATE'
    suggested_tasks: list[str]


class InvestigationPlanner(Tool):
    """Decision engine that determines workflow routing and action plans based on risk assessment."""

    def __init__(self) -> None:
        """Initialise the InvestigationPlanner."""
        super().__init__()
        self._logger = logging.getLogger(self.__class__.__name__)

    def plan_investigation(
        self, claim_id: str, risk_score: float, risk_level: str
    ) -> InvestigationPlan:
        """Create an investigation plan based on the claim ID, risk score, and risk level.

        Args:
            claim_id: Unique identifier for the claim.
            risk_score: Blended risk score (0.0 to 1.0) from the RiskEngine.
            risk_level: Risk level category ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL').

        Returns:
            InvestigationPlan: The workflow route and suggested tasks list.

        Raises:
            InvestigationPlannerError: If the risk score is invalid or out of bounds.
        """
        if not (0.0 <= risk_score <= 1.0):
            raise InvestigationPlannerError(
                f"Invalid risk score: {risk_score}. Must be in range [0.0, 1.0]."
            )

        try:
            if risk_score < 0.3 or risk_level == "LOW":
                should_call_llm = False
                route = "APPROVE"
                suggested_tasks = [
                    "Auto-approve claim payment (low risk).",
                    "Archive claim files and log transaction as normal.",
                ]
            elif risk_score < 0.8 or risk_level in ["MEDIUM", "HIGH"]:
                should_call_llm = True
                route = "REVIEW"
                suggested_tasks = [
                    "Flag case for standard claims adjuster review.",
                    "Collect evidence dossier from EvidenceBuilder.",
                    "Invoke LLM reasoning engine to generate summary narrative.",
                    "Verify vendor and agent credentials in local databases.",
                ]
            else:  # CRITICAL / risk_score >= 0.8
                should_call_llm = True
                route = "ESCALATE"
                suggested_tasks = [
                    "Freeze claim transactions immediately.",
                    "Aggregate complete evidence dossier for fraud investigation.",
                    "Invoke LLM reasoning agent for deep behavioral analysis.",
                    "Escalate case dossier to Senior Investigator.",
                    "Initiate SIU (Special Investigations Unit) review protocols.",
                ]

            self._logger.info(
                "Investigation plan created for claim %s: route=%s, llm=%s",
                claim_id,
                route,
                should_call_llm,
            )

            return InvestigationPlan(
                claim_id=claim_id,
                risk_score=risk_score,
                risk_level=risk_level,
                should_call_llm=should_call_llm,
                route=route,
                suggested_tasks=suggested_tasks,
            )

        except Exception as exc:
            if not isinstance(exc, InvestigationPlannerError):
                raise InvestigationPlannerError(
                    f"Investigation planning failed: {exc}"
                ) from exc
            raise

    def execute(
        self, claim_id: str, risk_score: float, risk_level: str
    ) -> InvestigationPlan:
        """Execute the planning tool.

        Args:
            claim_id: Unique claim identifier.
            risk_score: Blended risk score.
            risk_level: Blended risk level.

        Returns:
            InvestigationPlan: Planned investigation details.
        """
        return self.plan_investigation(claim_id, risk_score, risk_level)
