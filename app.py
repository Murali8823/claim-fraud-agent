"""
PS079 - Claims Fraud Investigation Agent
=========================================

Main application entry point.
Delegates all rendering to the Dashboard class.

No business logic should exist in this file.
"""

import logging
from ui.dashboard import Dashboard


def configure_logging() -> None:
    """Configure application-wide logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> None:
    """Application entry point. Initializes logging and renders the dashboard."""
    configure_logging()
    logger = logging.getLogger(__name__)
    logger.info("Starting Claims Fraud Investigation Agent")

    # TODO: Initialize the FraudAgent pipeline here once implemented
    dashboard = Dashboard()
    dashboard.render()


if __name__ == "__main__":
    main()
