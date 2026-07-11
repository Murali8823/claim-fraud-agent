"""Feature engineering module for claims fraud detection.

This module generates exactly the same 16 features that were used to
train the Isolation Forest model.  The feature transformations are a
faithful reproduction of the training notebook — no more, no less.

Feature list (in schema order)::

    claim_to_premium_ratio   CLAIM_AMOUNT / PREMIUM_AMOUNT
    days_policy_to_loss      (LOSS_DT − POLICY_EFF_DT).days
    days_loss_to_report      (REPORT_DT − LOSS_DT).days
    vendor_claim_count       Frequency of VENDOR_ID within the dataset
    agent_claim_count        Frequency of AGENT_ID within the dataset
    claim_amount             Raw CLAIM_AMOUNT
    incident_severity        Ordinal: Minor Loss→1, Major Loss→2, Total Loss→3
    any_injury               Binary 0/1  (passthrough)
    police_report            Binary 0/1  (passthrough)
    age                      Raw AGE     (passthrough)
    tenure                   Raw TENURE  (passthrough)
    family_members           Raw NO_OF_FAMILY_MEMBERS (passthrough)
    incident_hour            Raw INCIDENT_HOUR_OF_THE_DAY (passthrough)
    insurance_type           LabelEncoded INSURANCE_TYPE (alphabetical)
    risk_segmentation        LabelEncoded RISK_SEGMENTATION (alphabetical)
    employment_status        LabelEncoded EMPLOYMENT_STATUS (alphabetical)
"""

import json
import logging
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class FeatureEngineeringError(Exception):
    """Raised when feature schema loading or feature generation fails."""


# ---------------------------------------------------------------------------
# Encoding maps — locked to match sklearn LabelEncoder(alphabetical sort)
# used during training.  Hard-coded intentionally so that inference is
# deterministic and does not depend on the values present in a batch.
# ---------------------------------------------------------------------------

SEVERITY_MAP: Final[dict[str, int]] = {
    "Minor Loss": 1,
    "Major Loss": 2,
    "Total Loss": 3,
}

# LabelEncoder sorts classes alphabetically.
INSURANCE_TYPE_MAP: Final[dict[str, int]] = {
    "Health": 0,
    "Life": 1,
    "Mobile": 2,
    "Motor": 3,
    "Property": 4,
    "Travel": 5,
}

RISK_SEGMENTATION_MAP: Final[dict[str, int]] = {
    "H": 0,
    "L": 1,
    "M": 2,
}

EMPLOYMENT_STATUS_MAP: Final[dict[str, int]] = {
    "N": 0,
    "Y": 1,
}

# Raw-column requirements checked before we attempt any transformation.
_REQUIRED_INSURANCE_COLUMNS: Final[list[str]] = [
    "CLAIM_AMOUNT",
    "PREMIUM_AMOUNT",
    "LOSS_DT",
    "POLICY_EFF_DT",
    "REPORT_DT",
    "VENDOR_ID",
    "AGENT_ID",
    "INCIDENT_SEVERITY",
    "ANY_INJURY",
    "POLICE_REPORT_AVAILABLE",
    "AGE",
    "TENURE",
    "NO_OF_FAMILY_MEMBERS",
    "INCIDENT_HOUR_OF_THE_DAY",
    "INSURANCE_TYPE",
    "RISK_SEGMENTATION",
    "EMPLOYMENT_STATUS",
]


# ---------------------------------------------------------------------------
# FeatureEngineer
# ---------------------------------------------------------------------------

class FeatureEngineer:
    """Generates the 16 engineered features that match the trained model's
    feature schema.

    The class loads the expected column list from ``feature_schema.json``
    and guarantees that :meth:`transform` returns a DataFrame whose columns
    are in exactly the same order.

    Example::

        fe = FeatureEngineer()
        fe.load_schema()
        features_df = fe.transform(insurance_df)
    """

    def __init__(
        self,
        feature_schema_path: Path = Path("models/feature_schema.json"),
    ) -> None:
        """Initialise the FeatureEngineer.

        Args:
            feature_schema_path: Path to the JSON file containing the
                                 ordered list of feature column names
                                 expected by the trained model.
        """
        self._schema_path: Path = Path(feature_schema_path)
        self._feature_columns: list[str] = []
        self._logger: logging.Logger = logging.getLogger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def load_schema(self) -> list[str]:
        """Load the feature schema from the JSON configuration file.

        Populates ``self._feature_columns`` and returns the list.

        Returns:
            list[str]: Ordered list of feature column names expected by
                       the model.

        Raises:
            FeatureEngineeringError: If the file is missing, malformed,
                                     or empty.
        """
        if not self._schema_path.exists():
            raise FeatureEngineeringError(
                f"Feature schema file not found: {self._schema_path}"
            )

        try:
            with self._schema_path.open("r", encoding="utf-8") as fh:
                schema = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            raise FeatureEngineeringError(
                f"Failed to read feature schema: {exc}"
            ) from exc

        columns = schema.get("feature_columns")
        if not columns or not isinstance(columns, list):
            raise FeatureEngineeringError(
                "Feature schema must contain a non-empty 'feature_columns' list"
            )

        self._feature_columns = columns
        self._logger.info(
            "Loaded feature schema — %d features: %s",
            len(columns),
            columns,
        )
        return columns

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transform(self, insurance_df: pd.DataFrame) -> pd.DataFrame:
        """Generate the full feature matrix from insurance claims data.

        This is the **single entry-point** for feature generation.  It
        reproduces every transformation from the training notebook:

        1. Validate required source columns.
        2. Compute derived features (ratios, date diffs, frequencies).
        3. Map categorical columns to integers (ordinal + label-encoded).
        4. Replace infinities with NaN, then fill NaN with column medians.
        5. Select and reorder columns to match the schema.

        Args:
            insurance_df: DataFrame loaded by :class:`DataLoader` with
                          dates already parsed to ``datetime64``.

        Returns:
            pd.DataFrame: Feature matrix with exactly the columns defined
                          in ``feature_schema.json``, in the same order.

        Raises:
            FeatureEngineeringError: If the schema has not been loaded,
                                     required columns are missing, or
                                     any transformation fails.
        """
        if not self._feature_columns:
            raise FeatureEngineeringError(
                "Feature schema not loaded — call load_schema() first"
            )

        self._validate_input(insurance_df)

        self._logger.info(
            "Starting feature engineering on %d rows", len(insurance_df)
        )

        features = self._create_features(insurance_df)
        features = self._clean_numeric(features)
        features = self._select_and_order(features)

        self._logger.info(
            "Feature engineering complete — output shape %s", features.shape
        )
        return features

    # ------------------------------------------------------------------
    # Internal — validation
    # ------------------------------------------------------------------

    def _validate_input(self, df: pd.DataFrame) -> None:
        """Check that the insurance DataFrame has every column we need.

        Args:
            df: Raw insurance DataFrame.

        Raises:
            FeatureEngineeringError: If any required column is absent.
        """
        missing = [
            col for col in _REQUIRED_INSURANCE_COLUMNS
            if col not in df.columns
        ]
        if missing:
            raise FeatureEngineeringError(
                f"Insurance data is missing columns required for feature "
                f"engineering: {missing}"
            )

        # Date columns must already be datetime64
        for date_col in ("LOSS_DT", "POLICY_EFF_DT", "REPORT_DT"):
            if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
                raise FeatureEngineeringError(
                    f"Column '{date_col}' must be datetime64 — got "
                    f"{df[date_col].dtype}. Ensure DataLoader parsed dates."
                )

    # ------------------------------------------------------------------
    # Internal — feature creation  (mirrors the training notebook exactly)
    # ------------------------------------------------------------------

    def _create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive all 16 engineered features from the raw insurance data.

        This method faithfully reproduces the training notebook's feature
        engineering cell (execution_count 7) so that the Isolation Forest
        receives identically-shaped input at inference time.

        Args:
            df: Insurance DataFrame with parsed dates.

        Returns:
            pd.DataFrame: DataFrame containing the 16 feature columns
                          (plus any identifier columns are excluded later).
        """
        features = pd.DataFrame(index=df.index)

        # -- Ratio features ------------------------------------------------
        features["claim_to_premium_ratio"] = (
            df["CLAIM_AMOUNT"] / df["PREMIUM_AMOUNT"]
        )
        self._logger.debug("Created claim_to_premium_ratio")

        # -- Date-difference features --------------------------------------
        features["days_policy_to_loss"] = (
            df["LOSS_DT"] - df["POLICY_EFF_DT"]
        ).dt.days

        features["days_loss_to_report"] = (
            df["REPORT_DT"] - df["LOSS_DT"]
        ).dt.days
        self._logger.debug("Created date-difference features")

        # -- Frequency features (computed over the global dataset if available, otherwise local) --------
        # For single claim or small batch evaluation, computing value counts locally results in 
        # count=1 (out-of-distribution). We lookup the counts from the global claims database if available.
        global_path = self._schema_path.parent.parent / "data" / "insurance_data.csv"
        vendor_counts = None
        agent_counts = None

        if global_path.exists():
            try:
                # Load only required columns to save memory and time
                global_df = pd.read_csv(global_path, usecols=["VENDOR_ID", "AGENT_ID"])
                vendor_counts = global_df["VENDOR_ID"].value_counts()
                agent_counts = global_df["AGENT_ID"].value_counts()
                self._logger.info("Loaded global frequency counts from %s", global_path)
            except Exception as exc:
                self._logger.warning("Could not load global frequency counts: %s. Falling back to local counts.", exc)

        if vendor_counts is None:
            vendor_counts = df["VENDOR_ID"].value_counts()
        if agent_counts is None:
            agent_counts = df["AGENT_ID"].value_counts()

        features["vendor_claim_count"] = (
            df["VENDOR_ID"]
            .map(vendor_counts)
            .fillna(0)
        )

        features["agent_claim_count"] = (
            df["AGENT_ID"]
            .map(agent_counts)
            .fillna(0)
        )
        self._logger.debug("Created frequency features")

        # -- Passthrough numeric features ----------------------------------
        features["claim_amount"] = df["CLAIM_AMOUNT"]
        features["age"] = df["AGE"]
        features["tenure"] = df["TENURE"]
        features["family_members"] = df["NO_OF_FAMILY_MEMBERS"]
        features["incident_hour"] = df["INCIDENT_HOUR_OF_THE_DAY"]
        features["any_injury"] = df["ANY_INJURY"]
        features["police_report"] = df["POLICE_REPORT_AVAILABLE"]

        # -- Ordinal encoding: incident_severity ---------------------------
        features["incident_severity"] = (
            df["INCIDENT_SEVERITY"]
            .map(SEVERITY_MAP)
            .fillna(0)
        )
        self._log_unmapped(
            df["INCIDENT_SEVERITY"], SEVERITY_MAP, "INCIDENT_SEVERITY"
        )

        # -- Label encoding (alphabetical, matching training) --------------
        features["insurance_type"] = (
            df["INSURANCE_TYPE"]
            .map(INSURANCE_TYPE_MAP)
            .fillna(-1)
        )
        self._log_unmapped(
            df["INSURANCE_TYPE"], INSURANCE_TYPE_MAP, "INSURANCE_TYPE"
        )

        features["risk_segmentation"] = (
            df["RISK_SEGMENTATION"]
            .map(RISK_SEGMENTATION_MAP)
            .fillna(-1)
        )
        self._log_unmapped(
            df["RISK_SEGMENTATION"], RISK_SEGMENTATION_MAP, "RISK_SEGMENTATION"
        )

        features["employment_status"] = (
            df["EMPLOYMENT_STATUS"]
            .map(EMPLOYMENT_STATUS_MAP)
            .fillna(-1)
        )
        self._log_unmapped(
            df["EMPLOYMENT_STATUS"], EMPLOYMENT_STATUS_MAP, "EMPLOYMENT_STATUS"
        )

        return features

    # ------------------------------------------------------------------
    # Internal — cleaning
    # ------------------------------------------------------------------

    def _clean_numeric(self, features: pd.DataFrame) -> pd.DataFrame:
        """Replace infinities with NaN and fill NaN with column medians.

        This matches the training notebook's cleanup step exactly.

        Args:
            features: Feature DataFrame to clean.

        Returns:
            pd.DataFrame: Cleaned copy of the features.
        """
        features = features.copy()

        inf_count = np.isinf(features.select_dtypes(include=np.number)).sum().sum()
        if inf_count > 0:
            self._logger.warning(
                "Replacing %d infinite values with NaN", inf_count
            )

        features.replace([np.inf, -np.inf], np.nan, inplace=True)

        numeric_cols = features.select_dtypes(include=np.number).columns
        nan_before = features[numeric_cols].isna().sum().sum()

        if nan_before > 0:
            medians = features[numeric_cols].median()
            features[numeric_cols] = features[numeric_cols].fillna(medians)
            self._logger.info(
                "Filled %d NaN values with column medians", nan_before
            )

        return features

    # ------------------------------------------------------------------
    # Internal — column selection
    # ------------------------------------------------------------------

    def _select_and_order(self, features: pd.DataFrame) -> pd.DataFrame:
        """Select only the schema columns in the correct order.

        Args:
            features: Full feature DataFrame.

        Returns:
            pd.DataFrame: Subset with columns matching the schema.

        Raises:
            FeatureEngineeringError: If any expected column is missing
                                     from the generated features.
        """
        missing = [
            col for col in self._feature_columns
            if col not in features.columns
        ]
        if missing:
            raise FeatureEngineeringError(
                f"Generated features are missing schema columns: {missing}"
            )

        return features[self._feature_columns]

    # ------------------------------------------------------------------
    # Internal — helpers
    # ------------------------------------------------------------------

    def _log_unmapped(
        self,
        series: pd.Series,
        mapping: dict[str, int],
        column_name: str,
    ) -> None:
        """Log a warning if the series contains values absent from the map.

        Args:
            series:      Raw categorical column.
            mapping:     Expected value→int mapping.
            column_name: Column name for the log message.
        """
        known = set(mapping.keys())
        actual = set(series.dropna().unique())
        unknown = actual - known

        if unknown:
            self._logger.warning(
                "Column '%s' contains %d unmapped value(s): %s — "
                "these will be filled with the fallback",
                column_name,
                len(unknown),
                sorted(unknown),
            )
