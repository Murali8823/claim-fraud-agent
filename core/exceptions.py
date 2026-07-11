"""Custom exceptions for the Claims Fraud Investigation Agent."""


class FraudAgentError(Exception):
    """Base exception class for all fraud agent errors."""
    pass


class PredictionError(FraudAgentError):
    """Raised when model loading or prediction fails."""
    pass


class EvidenceBuilderError(FraudAgentError):
    """Raised when evidence building fails."""
    pass


class RiskEngineError(FraudAgentError):
    """Raised when risk engine evaluation fails."""
    pass


class InvestigationPlannerError(FraudAgentError):
    """Raised when workflow decision or routing fails."""
    pass


class LLMReasoningError(FraudAgentError):
    """Raised when LLM reasoning or prompt generation fails."""
    pass
