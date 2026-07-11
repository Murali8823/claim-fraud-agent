"""Integration tests for the FraudAgent orchestration agent."""

import os
from pathlib import Path
import pytest

from agents.fraud_agent import FraudAgent, InvestigationResult
from core.exceptions import FraudAgentError


class TestFraudAgent:
    """Test suite for the FraudAgent orchestration agent."""

    @pytest.fixture
    def agent(self) -> FraudAgent:
        """Fixture to provide an initialized FraudAgent in mock mode."""
        os.environ["MOCK_LLM"] = "1"
        agent = FraudAgent(data_dir=Path("data"), model_dir=Path("models"))
        agent.initialize()
        return agent

    def test_initialize(self, agent: FraudAgent) -> None:
        """Test components are initialized and data is cached."""
        assert agent._data_loader is not None
        assert agent._feature_engineer is not None
        assert agent._predictor is not None
        assert agent._evidence_builder is not None
        assert agent._risk_engine is not None
        assert agent._investigation_planner is not None
        assert agent._llm_agent is not None

        assert agent._insurance_df is not None
        assert len(agent._insurance_df) > 0

    def test_investigate_claim_valid(self, agent: FraudAgent) -> None:
        """Test end-to-end pipeline execution on a single valid claim."""
        # Retrieve the first transaction ID from cached data
        valid_id = str(agent._insurance_df.iloc[0]["TRANSACTION_ID"])

        result = agent.investigate_claim(valid_id)

        assert isinstance(result, InvestigationResult)
        assert result.claim_id == valid_id
        assert isinstance(result.customer_name, str)
        assert 0.0 <= result.risk_score <= 1.0
        assert result.risk_level in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        assert 0.0 <= result.anomaly_score <= 1.0
        assert isinstance(result.evidence, list)
        assert isinstance(result.recommendation, str)
        assert isinstance(result.agent_narrative, str)

    def test_investigate_claim_invalid_id_raises(self, agent: FraudAgent) -> None:
        """Test that looking up a non-existent claim ID raises FraudAgentError."""
        with pytest.raises(FraudAgentError):
            agent.investigate_claim("NON_EXISTENT_CLAIM_ID")

    def test_investigate_all(self, agent: FraudAgent) -> None:
        """Test investigating all claims (truncated to 3 rows for speed)."""
        original_df = agent._insurance_df
        agent._insurance_df = original_df.head(3)

        try:
            results = agent.investigate_all()

            assert isinstance(results, list)
            assert len(results) == 3
            for res in results:
                assert isinstance(res, InvestigationResult)
        finally:
            # Restore original DataFrame
            agent._insurance_df = original_df
