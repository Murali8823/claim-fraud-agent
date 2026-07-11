"""Risk engine module combining ML anomaly scores with business rules."""

import logging
from dataclasses import dataclass

from core.tool import Tool
from core.exceptions import RiskEngineError


@dataclass
class RiskAssessment:
    """Represents the outcome of a fraud risk assessment."""

    risk_score: float
    risk_level: str  # 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'
    recommendation: str
    evidence: list[str]
    anomaly_score: float


class RiskEngine(Tool):
    """Combines ML anomaly scores with business rules to produce a final risk assessment."""

    def __init__(
        self, anomaly_weight: float = 0.6, rules_weight: float = 0.4
    ) -> None:
        """Initialise the RiskEngine.

        Args:
            anomaly_weight: Weight allocated to the ML anomaly score (0.0 to 1.0).
            rules_weight: Weight allocated to the rule-based evidence score (0.0 to 1.0).
        """
        super().__init__()
        self._anomaly_weight = anomaly_weight
        self._rules_weight = rules_weight
        self._logger = logging.getLogger(self.__class__.__name__)

    def evaluate(
        self, anomaly_score: float, evidence: list[str]
    ) -> RiskAssessment:
        """Produce a final risk assessment by blending the anomaly score with rule-based evidence.

        Args:
            anomaly_score: Normalized anomaly score from the ML model (0.0–1.0).
            evidence: List of human-readable evidence statements.

        Returns:
            RiskAssessment: Complete risk assessment dataclass.

        Raises:
            RiskEngineError: If anomaly_score is out of bounds or negative.
        """
        if not (0.0 <= anomaly_score <= 1.0):
            raise RiskEngineError(
                f"Invalid anomaly score: {anomaly_score}. Must be in range [0.0, 1.0]."
            )

        try:
            # 1. Calculate rule-based score from evidence items
            rule_score = self._calculate_rule_score(evidence)

            # 2. Blend scores using defined weights
            total_weight = self._anomaly_weight + self._rules_weight
            if total_weight == 0:
                raise RiskEngineError("Sum of anomaly_weight and rules_weight cannot be zero.")

            raw_blend = (
                (anomaly_score * self._anomaly_weight) +
                (rule_score * self._rules_weight)
            ) / total_weight

            risk_score = float(raw_blend)

            # 3. Determine risk level
            risk_level = self._determine_risk_level(risk_score)

            # 4. Generate recommendation
            recommendation = self._generate_recommendation(risk_level)

            self._logger.info(
                "Risk assessment evaluated: score=%.2f, level=%s",
                risk_score,
                risk_level,
            )

            return RiskAssessment(
                risk_score=risk_score,
                risk_level=risk_level,
                recommendation=recommendation,
                evidence=evidence,
                anomaly_score=anomaly_score,
            )

        except Exception as exc:
            if not isinstance(exc, RiskEngineError):
                raise RiskEngineError(f"Risk evaluation failed: {exc}") from exc
            raise

    def _calculate_rule_score(self, evidence: list[str]) -> float:
        """Derive a numerical rule score from the number and nature of evidence items.

        Critical anomalies (e.g. dates matching before policies) weigh more.

        Args:
            evidence: List of evidence statements.

        Returns:
            float: Rule-based score in the range [0.0, 1.0].
        """
        if not evidence:
            return 0.0

        score = 0.0
        for item in evidence:
            if "critical anomaly" in item.lower():
                score += 0.5
            else:
                score += 0.2

        return min(score, 1.0)

    def _determine_risk_level(self, risk_score: float) -> str:
        """Map a composite risk score to a categorical risk level.

        Thresholds:
            - < 0.3  → 'LOW'
            - < 0.6  → 'MEDIUM'
            - < 0.8  → 'HIGH'
            - >= 0.8 → 'CRITICAL'

        Args:
            risk_score: Composite risk score (0.0–1.0).

        Returns:
            str: One of 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'.
        """
        if risk_score < 0.3:
            return "LOW"
        elif risk_score < 0.6:
            return "MEDIUM"
        elif risk_score < 0.8:
            return "HIGH"
        else:
            return "CRITICAL"

    def _generate_recommendation(self, risk_level: str) -> str:
        """Generate an action recommendation based on the risk level.

        Args:
            risk_level: Categorical risk level string.

        Returns:
            str: Human-readable recommendation for the claims adjuster.
        """
        if risk_level == "LOW":
            return "Approved. No further investigation required."
        elif risk_level == "MEDIUM":
            return "Review recommended. Conduct routine checks on flagged evidence."
        elif risk_level == "HIGH":
            return "Escalate. Plan full investigation and request LLM review."
        else:  # CRITICAL
            return "Immediate action required. Escalate to Senior Investigator."

    def execute(self, anomaly_score: float, evidence: list[str]) -> RiskAssessment:
        """Execute risk assessment.

        Args:
            anomaly_score: Normalized anomaly score.
            evidence: List of evidence statements.

        Returns:
            RiskAssessment: Completed risk assessment details.
        """
        return self.evaluate(anomaly_score, evidence)
