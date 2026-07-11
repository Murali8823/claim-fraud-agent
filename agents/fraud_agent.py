"""Orchestration agent for claims fraud investigation."""

from dataclasses import dataclass
from pathlib import Path
import logging
from typing import Any

import pandas as pd

from core.data_loader import DataLoader
from core.feature_engineering import FeatureEngineer
from core.predictor import Predictor
from core.evidence_builder import EvidenceBuilder
from core.risk_engine import RiskEngine
from agents.investigation_planner import InvestigationPlanner
from agents.llm_reasoning import LLMReasoningAgent
from core.exceptions import FraudAgentError


@dataclass
class InvestigationResult:
    """Complete investigation result for a single claim."""

    claim_id: str
    customer_name: str
    risk_score: float
    risk_level: str
    anomaly_score: float
    evidence: list[str]
    recommendation: str
    agent_narrative: str


class FraudAgent:
    """Orchestrates the entire claims fraud investigation pipeline.

    FraudAgent acts as the public interface for the system backend.
    """

    def __init__(
        self,
        data_dir: Path = Path("data"),
        model_dir: Path = Path("models"),
    ) -> None:
        """Initialise the FraudAgent.

        Args:
            data_dir: Path containing raw claims and entity CSV files.
            model_dir: Path containing trained model artifacts.
        """
        self._data_dir = Path(data_dir)
        self._model_dir = Path(model_dir)
        self._logger = logging.getLogger(self.__class__.__name__)

        self._data_loader = None
        self._feature_engineer = None
        self._predictor = None
        self._evidence_builder = None
        self._risk_engine = None
        self._investigation_planner = None
        self._llm_agent = None

        # DataFrames loaded during initialization
        self._insurance_df = None
        self._vendor_df = None
        self._employee_df = None

    def initialize(self) -> None:
        """Initialize all pipeline components and load the datasets.

        Instantiates the data loader, feature engineer, predictor,
        evidence builder, risk engine, investigation planner, and LLM reasoning agent.

        Raises:
            FraudAgentError: If components fail to load or initialize.
        """
        self._logger.info("Initializing FraudAgent components...")

        try:
            # 1. Instantiate modules
            # DataLoader expects the project root, which is the parent of data_dir
            self._data_loader = DataLoader(project_root=self._data_dir.parent)
            self._feature_engineer = FeatureEngineer(
                feature_schema_path=self._model_dir / "feature_schema.json"
            )
            self._predictor = Predictor(model_dir=self._model_dir)
            self._evidence_builder = EvidenceBuilder(data_dir=self._data_dir)
            self._risk_engine = RiskEngine()
            self._investigation_planner = InvestigationPlanner()
            self._llm_agent = LLMReasoningAgent()

            # 2. Run module loading routines
            self._feature_engineer.load_schema()
            self._predictor.load_model()

            # 3. Cache source DataFrames for lookup efficiency
            self._insurance_df, self._vendor_df, self._employee_df = (
                self._data_loader.load_all()
            )

            self._logger.info("FraudAgent initialization completed successfully")

        except Exception as exc:
            self._logger.error("FraudAgent initialization failed: %s", exc)
            raise FraudAgentError(f"FraudAgent initialization failed: {exc}") from exc

    def investigate_claim(self, claim_id: str) -> InvestigationResult:
        """Run the full investigation pipeline for a single claim.

        Args:
            claim_id: Unique transaction ID of the claim to investigate.

        Returns:
            InvestigationResult: The complete investigation outcome.

        Raises:
            FraudAgentError: If the claim is not found or the pipeline fails.
        """
        if self._insurance_df is None:
            self.initialize()

        # Handle numeric vs string claim IDs gracefully
        try:
            typed_id = (
                float(claim_id) if "." in str(claim_id) else int(claim_id)
            )
        except ValueError:
            typed_id = claim_id

        matches = self._insurance_df[
            (self._insurance_df["TRANSACTION_ID"] == claim_id)
            | (self._insurance_df["TRANSACTION_ID"] == typed_id)
        ]

        if matches.empty:
            raise FraudAgentError(
                f"Claim ID '{claim_id}' not found in the claims database."
            )

        claim_row = matches.iloc[0]
        return self._run_pipeline(claim_row)

    def investigate_all(self) -> list[InvestigationResult]:
        """Run the investigation pipeline for every claim in the dataset.

        Returns:
            list[InvestigationResult]: Results for all investigated claims.

        Raises:
            FraudAgentError: If the pipeline execution fails.
        """
        if self._insurance_df is None:
            self.initialize()

        self._logger.info(
            "Running batch investigation for %d claims...", len(self._insurance_df)
        )

        results = []
        for idx, row in self._insurance_df.iterrows():
            try:
                res = self._run_pipeline(row)
                results.append(res)
            except Exception as e:
                self._logger.warning(
                    "Skipping claim %s due to error: %s",
                    row.get("TRANSACTION_ID"),
                    e,
                )

        self._logger.info(
            "Batch investigation completed. Succeeded: %d/%d",
            len(results),
            len(self._insurance_df),
        )
        return results

    def _run_pipeline(self, claim_row: pd.Series) -> InvestigationResult:
        """Execute the end-to-end pipeline on a single claim row.

        Args:
            claim_row: A pandas Series representing one claim record.

        Returns:
            InvestigationResult: The assembled investigation result.
        """
        claim_id = str(claim_row["TRANSACTION_ID"])
        customer_name = str(claim_row["CUSTOMER_NAME"])

        try:
            # 1. Feature Engineering
            # FeatureEngineer requires a DataFrame as input
            claim_df = pd.DataFrame([claim_row])
            features_df = self._feature_engineer.transform(claim_df)
            features = features_df.iloc[0]

            # 2. ML Prediction
            pred_df = self._predictor.predict(features_df)
            anomaly_score = float(pred_df.iloc[0]["normalized_score"])

            # 3. Evidence Generation
            evidence = self._evidence_builder.build_evidence(claim_row, features)

            # 4. Risk Scoring
            assessment = self._risk_engine.evaluate(anomaly_score, evidence)

            # 5. Investigation Planning
            plan = self._investigation_planner.plan_investigation(
                claim_id, assessment.risk_score, assessment.risk_level
            )

            # 6. LLM Reasoning Narrative
            if plan.should_call_llm:
                claim_data = claim_row.to_dict()
                risk_assessment = {
                    "risk_score": assessment.risk_score,
                    "risk_level": assessment.risk_level,
                    "anomaly_score": assessment.anomaly_score,
                }
                llm_response = self._llm_agent.generate_narrative(
                    claim_data, risk_assessment, evidence
                )

                risk_level = llm_response.get("confidence", assessment.risk_level)
                agent_narrative = llm_response.get("reasoning", "")
                recommendation = llm_response.get(
                    "recommendation", assessment.recommendation
                )
            else:
                risk_level = assessment.risk_level
                agent_narrative = (
                    "LLM narrative bypassed (low risk claim). Claim details validated "
                    "successfully by automated business rules."
                )
                recommendation = assessment.recommendation

            return InvestigationResult(
                claim_id=claim_id,
                customer_name=customer_name,
                risk_score=assessment.risk_score,
                risk_level=risk_level,
                anomaly_score=anomaly_score,
                evidence=evidence,
                recommendation=recommendation,
                agent_narrative=agent_narrative,
            )

        except Exception as exc:
            self._logger.error("Pipeline run failed for claim %s: %s", claim_id, exc)
            raise FraudAgentError(
                f"Failed to execute pipeline for claim {claim_id}: {exc}"
            ) from exc

    def _generate_narrative(
        self,
        claim_data: dict,
        risk_assessment: dict,
        evidence: list[str],
    ) -> str:
        """Generate an LLM-powered narrative for the investigation.

        Args:
            claim_data: Dictionary of claim attributes.
            risk_assessment: Dictionary with risk scoring details.
            evidence: List of evidence strings.

        Returns:
            str: A human-readable narrative produced by the LLM.
        """
        res = self._llm_agent.generate_narrative(
            claim_data, risk_assessment, evidence
        )
        return res.get("reasoning", "")
