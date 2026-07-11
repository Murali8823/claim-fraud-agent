"""Unit tests for the FastAPI REST API service endpoints."""

import os
from typing import Any
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ui.api import APIService


class TestAPI:
    """Test suite for the REST API endpoints."""

    @pytest.fixture
    def client(self) -> TestClient:
        """Fixture to provide a TestClient for the FastAPI app in mock mode."""
        os.environ["MOCK_LLM"] = "1"
        dashboard = APIService()
        # Initialize the FraudAgent immediately for testing
        dashboard._lazy_init()
        return TestClient(dashboard.app)

    def test_root_endpoint(self, client: TestClient) -> None:
        """Test the root status endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "PS079" in data["name"]
        assert "model_metrics" in data

    def test_get_all_claims(self, client: TestClient) -> None:
        """Test retrieving all claims summaries."""
        response = client.get("/claims")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 0
        assert "TRANSACTION_ID" in data[0]
        assert "CUSTOMER_NAME" in data[0]

    def test_investigate_claim(self, client: TestClient) -> None:
        """Test investigating a valid claim ID."""
        claims_resp = client.get("/claims")
        valid_id = str(claims_resp.json()[0]["TRANSACTION_ID"])

        response = client.post(f"/claims/investigate/{valid_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["claim_id"] == valid_id
        assert "risk_score" in data
        assert "risk_level" in data
        assert "agent_narrative" in data

    def test_investigate_claim_invalid_raises(self, client: TestClient) -> None:
        """Test that investigating a non-existent claim ID returns 404."""
        response = client.post("/claims/investigate/INVALID_ID")
        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_get_claim_report_markdown(self, client: TestClient) -> None:
        """Test retrieving a claim report in markdown format."""
        claims_resp = client.get("/claims")
        valid_id = str(claims_resp.json()[0]["TRANSACTION_ID"])

        response = client.get(f"/claims/report/{valid_id}?format=markdown")
        assert response.status_code == 200
        data = response.json()
        assert "report" in data
        assert "Fraud Investigation Report" in data["report"]

    def test_investigate_payload(self, client: TestClient) -> None:
        """Test submitting a raw claim payload directly."""
        claims_resp = client.get("/claims")
        valid_id = claims_resp.json()[0]["TRANSACTION_ID"]

        dashboard = APIService()
        dashboard._lazy_init()
        assert dashboard._agent is not None
        assert dashboard._agent._insurance_df is not None

        raw_row = dashboard._agent._insurance_df[
            dashboard._agent._insurance_df["TRANSACTION_ID"] == valid_id
        ].iloc[0]

        payload = raw_row.to_dict()
        for k, v in payload.items():
            if hasattr(v, "isoformat"):
                payload[k] = v.strftime("%Y-%m-%d %H:%M:%S")
            elif pd.isna(v):
                payload[k] = None

        response = client.post("/claims/investigate-payload", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["claim_id"] == str(valid_id)
        assert "risk_score" in data
        assert "risk_level" in data
