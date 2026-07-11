"""Evidence builder module for translating model outputs into human-readable statements."""

import logging
from pathlib import Path
import pandas as pd

from core.tool import Tool
from core.exceptions import EvidenceBuilderError


class EvidenceBuilder(Tool):
    """Converts numerical features and scores into human-readable evidence statements."""

    def __init__(self, data_dir: Path = Path("data")) -> None:
        """Initialise the EvidenceBuilder.

        Args:
            data_dir: Path to directory containing reference datasets for lookups.
        """
        super().__init__()
        self._logger = logging.getLogger(self.__class__.__name__)
        self._data_dir = Path(data_dir)
        self._vendors_df = None
        self._employees_df = None
        self._load_reference_data()

    def _load_reference_data(self) -> None:
        """Load vendor and employee reference data if files are available."""
        vendor_path = self._data_dir / "vendor_data.csv"
        employee_path = self._data_dir / "employee_data.csv"

        if vendor_path.exists():
            try:
                self._vendors_df = pd.read_csv(vendor_path)
                self._logger.info("Loaded vendor data for name lookup")
            except Exception as e:
                self._logger.warning("Could not load vendor data for name lookup: %s", e)

        if employee_path.exists():
            try:
                self._employees_df = pd.read_csv(employee_path)
                self._logger.info("Loaded employee data for name lookup")
            except Exception as e:
                self._logger.warning("Could not load employee data for name lookup: %s", e)

    def _get_vendor_name(self, vendor_id: str) -> str:
        """Resolve vendor name by vendor ID, falling back to ID if not found."""
        if self._vendors_df is not None and "VENDOR_ID" in self._vendors_df.columns:
            # Handle float/int matching
            try:
                v_id_typed = float(vendor_id) if "." in str(vendor_id) else int(vendor_id)
            except ValueError:
                v_id_typed = vendor_id

            matches = self._vendors_df[
                (self._vendors_df["VENDOR_ID"] == vendor_id) |
                (self._vendors_df["VENDOR_ID"] == v_id_typed)
            ]
            if not matches.empty and "VENDOR_NAME" in matches.columns:
                return str(matches.iloc[0]["VENDOR_NAME"])
        return f"Vendor {vendor_id}"

    def _get_agent_name(self, agent_id: str) -> str:
        """Resolve agent/employee name by agent ID, falling back to ID if not found."""
        if self._employees_df is not None and "AGENT_ID" in self._employees_df.columns:
            try:
                a_id_typed = float(agent_id) if "." in str(agent_id) else int(agent_id)
            except ValueError:
                a_id_typed = agent_id

            matches = self._employees_df[
                (self._employees_df["AGENT_ID"] == agent_id) |
                (self._employees_df["AGENT_ID"] == a_id_typed)
            ]
            if not matches.empty and "AGENT_NAME" in matches.columns:
                return str(matches.iloc[0]["AGENT_NAME"])
        return f"Agent {agent_id}"

    def build_evidence(
        self, claim_row: pd.Series, features: pd.Series
    ) -> list[str]:
        """Build a list of human-readable evidence statements for a single claim.

        Examines key features such as claim-to-premium ratio, reporting delay,
        vendor activity, and agent activity to flag suspicious patterns.

        Args:
            claim_row: Original claim record from the insurance dataset.
            features: Engineered feature values for the same claim.

        Returns:
            list[str]: Evidence statements describing suspicious indicators.
        """
        evidence_list: list[str] = []

        try:
            # 1. Check claim-to-premium ratio
            ratio_evidence = self._check_premium_ratio(features)
            if ratio_evidence:
                evidence_list.append(ratio_evidence)

            # 2. Check reporting delay
            delay_evidence = self._check_reporting_delay(features)
            if delay_evidence:
                evidence_list.append(delay_evidence)

            # 3. Check policy inception to loss date timeline
            inception_evidence = self._check_policy_loss_timeline(features)
            if inception_evidence:
                evidence_list.append(inception_evidence)

            # 4. Check vendor claim volume
            vendor_evidence = self._check_vendor_activity(features, claim_row)
            if vendor_evidence:
                evidence_list.append(vendor_evidence)

            # 5. Check agent claim volume
            agent_evidence = self._check_agent_activity(features, claim_row)
            if agent_evidence:
                evidence_list.append(agent_evidence)

            # 6. Check late-night incident timing
            hour_evidence = self._check_incident_hour(features)
            if hour_evidence:
                evidence_list.append(hour_evidence)

            # 7. Check high-severity incident without police report
            police_evidence = self._check_police_report_need(claim_row)
            if police_evidence:
                evidence_list.append(police_evidence)

        except Exception as exc:
            self._logger.error("Failed to build evidence: %s", exc)
            raise EvidenceBuilderError(f"Evidence building failed: {exc}") from exc

        return evidence_list

    def _safe_int(self, val, default: int = 0) -> int:
        """Safely convert a feature value to an integer, handling NaN and strings."""
        if pd.isna(val):
            return default
        try:
            return int(float(val))
        except (ValueError, TypeError):
            return default

    def _check_premium_ratio(self, features: pd.Series) -> str | None:
        """Check whether the claim-to-premium ratio exceeds a suspicious threshold.

        Args:
            features: Engineered feature values for a single claim.

        Returns:
            str | None: Evidence statement if suspicious, otherwise None.
        """
        ratio = float(features.get("claim_to_premium_ratio", 0.0))
        if pd.isna(ratio):
            ratio = 0.0
        if ratio > 5.0:
            return f"Claim amount exceeds premium by {ratio:.1f}x."
        return None

    def _check_reporting_delay(self, features: pd.Series) -> str | None:
        """Check whether the delay between loss and report dates is unusually long or anomalous.

        Args:
            features: Engineered feature values for a single claim.

        Returns:
            str | None: Evidence statement if suspicious, otherwise None.
        """
        days = self._safe_int(features.get("days_loss_to_report", 0))
        if days > 30:
            return f"Delay between incident loss date and reporting date is unusually long ({days} days)."
        elif days < 0:
            return f"Critical anomaly: Claim was reported {abs(days)} days before the loss incident actually occurred."
        return None

    def _check_policy_loss_timeline(self, features: pd.Series) -> str | None:
        """Check whether the incident occurred suspiciously close to policy inception.

        Args:
            features: Engineered feature values for a single claim.

        Returns:
            str | None: Evidence statement if suspicious, otherwise None.
        """
        days = self._safe_int(features.get("days_policy_to_loss", 0))
        if days < 0:
            return f"Critical anomaly: Loss occurred {abs(days)} days before the policy became effective."
        elif days < 30:
            return f"Incident occurred only {days} days after policy inception, indicating potential pre-existing damage."
        return None

    def _check_vendor_activity(self, features: pd.Series, claim_row: pd.Series) -> str | None:
        """Check whether the associated vendor has an unusually high claim count.

        Args:
            features: Engineered feature values for a single claim.

        Returns:
            str | None: Evidence statement if suspicious, otherwise None.
        """
        count = self._safe_int(features.get("vendor_claim_count", 0))
        # Threshold of 20 corresponds to approximately top 10% of frequency in training data
        if count >= 20:
            vendor_id = str(claim_row.get("VENDOR_ID", ""))
            vendor_name = self._get_vendor_name(vendor_id)
            return f"Associated vendor '{vendor_name}' (ID: {vendor_id}) has an unusually high claim count of {count} claims in the database."
        return None

    def _check_agent_activity(self, features: pd.Series, claim_row: pd.Series) -> str | None:
        """Check whether the associated agent has an unusually high claim count.

        Args:
            features: Engineered feature values for a single claim.

        Returns:
            str | None: Evidence statement if suspicious, otherwise None.
        """
        count = self._safe_int(features.get("agent_claim_count", 0))
        # Threshold of 12 corresponds to approximately top 10% of frequency in training data
        if count >= 12:
            agent_id = str(claim_row.get("AGENT_ID", ""))
            agent_name = self._get_agent_name(agent_id)
            return f"Associated agent '{agent_name}' (ID: {agent_id}) has handled an unusually high claim count of {count} claims in the database."
        return None

    def _check_incident_hour(self, features: pd.Series) -> str | None:
        """Check if the incident occurred during typical high-risk late-night hours.

        Args:
            features: Engineered feature values for a single claim.

        Returns:
            str | None: Evidence statement if suspicious, otherwise None.
        """
        hour = self._safe_int(features.get("incident_hour", -1))
        if 0 <= hour <= 5:
            return f"Incident occurred late at night ({hour:02d}:00), which is statistically associated with higher fraud rates."
        return None

    def _check_police_report_need(self, claim_row: pd.Series) -> str | None:
        """Check if police report is missing despite major incident severity.

        Args:
            claim_row: Original claim record.

        Returns:
            str | None: Evidence statement if suspicious, otherwise None.
        """
        severity = claim_row.get("INCIDENT_SEVERITY", "")
        police = str(claim_row.get("POLICE_REPORT_AVAILABLE", "")).strip().upper()
        if severity in ["Major Loss", "Total Loss"] and police not in ["Y", "YES"]:
            return f"No police report was filed/available despite a high-severity incident ({severity})."
        return None

    def execute(self, claim_row: pd.Series, features: pd.Series) -> list[str]:
        """Execute evidence building.

        Args:
            claim_row: Original claim record.
            features: Engineered feature values.

        Returns:
            list[str]: Evidence statements describing suspicious indicators.
        """
        return self.build_evidence(claim_row, features)
