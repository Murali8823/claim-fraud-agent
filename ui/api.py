"""FastAPI-based REST API for AWS cloud-native deployment."""

import logging
from typing import Any
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Body

from agents.fraud_agent import FraudAgent
from reports.report_generator import ReportGenerator


class APIService:
    """FastAPI REST API service providing endpoints for AWS deployments."""

    def __init__(self) -> None:
        """Initialise the API service."""
        self._logger = logging.getLogger(self.__class__.__name__)
        self.app = FastAPI(
            title="PS079 Claims Fraud Investigation Agent API",
            description="REST API for Claims Fraud detection and investigation.",
            version="1.0.0",
        )
        self._agent = None
        self._setup_routes()

    def _lazy_init(self) -> None:
        """Initialize the orchestration agent and report generator."""
        if self._agent is None:
            self._logger.info("Initializing cached FraudAgent for API...")
            try:
                self._agent = FraudAgent()
                self._agent.initialize()
                self._agent._report_generator = ReportGenerator()
            except Exception as e:
                self._logger.error("Failed to initialize FraudAgent: %s", e)
                raise RuntimeError(f"API backend failed to initialize FraudAgent: {e}")

    def _setup_routes(self) -> None:
        """Set up all FastAPI endpoint routes."""

        @self.app.get("/", tags=["Health & Status"])
        def root() -> dict[str, Any]:
            return {
                "name": "PS079 Claims Fraud Investigation Agent API",
                "version": "1.0.0",
                "status": "healthy",
                "documentation": "/docs",
                "model_metrics": {
                    "accuracy": "94.85%",
                    "precision": "46.00%",
                    "recall": "48.00%",
                    "roc_auc": 0.945,
                },
            }

        @self.app.get("/claims", tags=["Claims"])
        def get_all_claims() -> list[dict[str, Any]]:
            self._lazy_init()
            df = self._agent._insurance_df
            if df is None:
                raise HTTPException(
                    status_code=500, detail="Source claims database not loaded."
                )

            summary_cols = [
                "TRANSACTION_ID",
                "CUSTOMER_ID",
                "CUSTOMER_NAME",
                "CLAIM_AMOUNT",
                "PREMIUM_AMOUNT",
                "LOSS_DT",
            ]
            df_copy = df[summary_cols].copy()
            df_copy["LOSS_DT"] = df_copy["LOSS_DT"].dt.strftime("%Y-%m-%d")
            return df_copy.to_dict(orient="records")

        @self.app.post("/claims/investigate/{claim_id}", tags=["Investigation"])
        def investigate_claim(claim_id: str) -> dict[str, Any]:
            self._lazy_init()
            try:
                result = self._agent.investigate_claim(claim_id)
                return self._agent._report_generator.generate_json_report(result)
            except Exception as e:
                raise HTTPException(status_code=404, detail=str(e))

        @self.app.get("/claims/report/{claim_id}", tags=["Investigation"])
        def get_claim_report(claim_id: str, format: str = "markdown") -> dict[str, Any]:
            self._lazy_init()
            try:
                result = self._agent.investigate_claim(claim_id)
                if format.lower() == "json":
                    content = self._agent._report_generator.generate_json_report(result)
                    return {"report": content}
                else:
                    content_md = self._agent._report_generator.generate_markdown_report(result)
                    return {"report": content_md}
            except Exception as e:
                raise HTTPException(status_code=404, detail=str(e))

        @self.app.post("/claims/investigate-payload", tags=["Investigation"])
        def investigate_payload(claim_payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
            self._lazy_init()
            try:
                for col in ["TXN_DATE_TIME", "POLICY_EFF_DT", "LOSS_DT", "REPORT_DT"]:
                    if col in claim_payload and claim_payload[col] is not None:
                        claim_payload[col] = pd.to_datetime(claim_payload[col])

                if "POLICE_REPORT_AVAILABLE" in claim_payload:
                    val = claim_payload["POLICE_REPORT_AVAILABLE"]
                    if val in ["Y", "y"]:
                        claim_payload["POLICE_REPORT_AVAILABLE"] = 1
                    elif val in ["N", "n"]:
                        claim_payload["POLICE_REPORT_AVAILABLE"] = 0
                    else:
                        try:
                            claim_payload["POLICE_REPORT_AVAILABLE"] = int(val)
                        except (ValueError, TypeError):
                            pass

                claim_row = pd.Series(claim_payload)
                result = self._agent._run_pipeline(claim_row)
                return self._agent._report_generator.generate_json_report(result)
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Real-time pipeline execution failed: {e}",
                )

        @self.app.post("/claims/batch-investigate", tags=["Batch Processing"])
        def run_batch_investigate() -> dict[str, Any]:
            self._lazy_init()
            try:
                results = self._agent.investigate_all()
                batch_md = self._agent._report_generator.generate_batch_report(results)
                saved_path = self._agent._report_generator.save_report(
                    batch_md, "batch_report.md"
                )
                return {
                    "total_claims": len(results),
                    "summary": {
                        "LOW": sum(1 for r in results if r.risk_level == "LOW"),
                        "MEDIUM": sum(1 for r in results if r.risk_level == "MEDIUM"),
                        "HIGH": sum(1 for r in results if r.risk_level == "HIGH"),
                        "CRITICAL": sum(1 for r in results if r.risk_level == "CRITICAL"),
                    },
                    "batch_report_saved_path": str(saved_path),
                }
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

    def start(self, host: str = "0.0.0.0", port: int = 8000) -> None:
        """Launch the REST API server."""
        uvicorn.run(self.app, host=host, port=port)
