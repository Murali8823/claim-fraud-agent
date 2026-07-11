"""Base tool interface module for the Claims Fraud Investigation Agent."""

from abc import ABC, abstractmethod
from typing import Any


class Tool(ABC):
    """Abstract base class representing a single processing tool or agent component.

    All specialized pipeline modules (Predictor, EvidenceBuilder, RiskEngine,
    etc.) must inherit from this class and implement the `execute` method.
    """

    @abstractmethod
    def execute(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the tool's core operations.

        Args:
            *args: Position-dependent arguments for the tool.
            **kwargs: Keyword arguments for the tool.

        Returns:
            Any: The output of the tool execution.
        """
        pass
