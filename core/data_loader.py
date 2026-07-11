"""Data loading and validation module for insurance claims fraud detection.

This module provides the ``DataLoader`` class which is responsible for
locating, reading, validating, and returning the three core CSV datasets
required by the fraud investigation pipeline.
"""

import logging
from pathlib import Path
from typing import Final

import pandas as pd


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class DataLoadError(Exception):
    """Raised when data loading or schema validation fails.

    Attributes:
        dataset_name: Name of the dataset that caused the error.
        detail:       Human-readable description of the problem.
    """

    def __init__(self, dataset_name: str, detail: str) -> None:
        self.dataset_name = dataset_name
        self.detail = detail
        super().__init__(f"[{dataset_name}] {detail}")


# ---------------------------------------------------------------------------
# Column schema constants
# ---------------------------------------------------------------------------

INSURANCE_REQUIRED_COLUMNS: Final[list[str]] = [
    "TXN_DATE_TIME",
    "TRANSACTION_ID",
    "CUSTOMER_ID",
    "POLICY_NUMBER",
    "POLICY_EFF_DT",
    "LOSS_DT",
    "REPORT_DT",
    "INSURANCE_TYPE",
    "PREMIUM_AMOUNT",
    "CLAIM_AMOUNT",
    "CUSTOMER_NAME",
    "ADDRESS_LINE1",
    "CITY",
    "STATE",
    "POSTAL_CODE",
    "AGE",
    "TENURE",
    "EMPLOYMENT_STATUS",
    "NO_OF_FAMILY_MEMBERS",
    "RISK_SEGMENTATION",
    "INCIDENT_SEVERITY",
    "ANY_INJURY",
    "POLICE_REPORT_AVAILABLE",
    "INCIDENT_HOUR_OF_THE_DAY",
    "AGENT_ID",
    "VENDOR_ID",
]

VENDOR_REQUIRED_COLUMNS: Final[list[str]] = [
    "VENDOR_ID",
    "VENDOR_NAME",
    "CITY",
    "STATE",
    "POSTAL_CODE",
]

EMPLOYEE_REQUIRED_COLUMNS: Final[list[str]] = [
    "AGENT_ID",
    "AGENT_NAME",
    "DATE_OF_JOINING",
    "CITY",
    "STATE",
    "POSTAL_CODE",
]

# Date columns that must be parsed for each dataset
_INSURANCE_DATE_COLUMNS: Final[list[str]] = [
    "TXN_DATE_TIME",
    "POLICY_EFF_DT",
    "LOSS_DT",
    "REPORT_DT",
]

_EMPLOYEE_DATE_COLUMNS: Final[list[str]] = [
    "DATE_OF_JOINING",
]


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

class DataLoader:
    """Loads and validates insurance, vendor, and employee CSV data.

    The loader is initialised with a *project_root* path and automatically
    resolves the ``data/`` subdirectory.  Each ``load_*`` method:

    1. Checks that the target CSV file exists on disk.
    2. Reads the CSV into a :class:`pandas.DataFrame`.
    3. Validates that all mandatory columns are present.
    4. Parses date/datetime columns into proper ``datetime64`` types.
    5. Returns the validated DataFrame, or raises :class:`DataLoadError`.

    Example::

        loader = DataLoader(Path("."))
        insurance_df = loader.load_insurance_data()
        vendor_df    = loader.load_vendor_data()
        employee_df  = loader.load_employee_data()
    """

    def __init__(self, project_root: Path = Path(".")) -> None:
        """Initialise the DataLoader.

        Args:
            project_root: Root directory of the project.  The loader
                          expects a ``data/`` subdirectory underneath.
        """
        self._project_root: Path = Path(project_root).resolve()
        self._data_dir: Path = self._project_root / "data"
        self._logger: logging.Logger = logging.getLogger(self.__class__.__name__)

        self._logger.info("DataLoader initialised — data_dir=%s", self._data_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_insurance_data(self) -> pd.DataFrame:
        """Load and validate ``insurance_data.csv``.

        Returns:
            pd.DataFrame: Validated insurance claims data with parsed dates.

        Raises:
            DataLoadError: If the file is missing or mandatory columns
                           are absent.
        """
        file_path = self._data_dir / "insurance_data.csv"
        dataset_name = "insurance_data"

        df = self._read_csv(file_path, dataset_name)
        self._validate_schema(df, INSURANCE_REQUIRED_COLUMNS, dataset_name)
        df = self._parse_dates(df, _INSURANCE_DATE_COLUMNS, dataset_name)

        self._logger.info(
            "Loaded %s — %d rows, %d columns",
            dataset_name,
            len(df),
            len(df.columns),
        )
        return df

    def load_vendor_data(self) -> pd.DataFrame:
        """Load and validate ``vendor_data.csv``.

        Returns:
            pd.DataFrame: Validated vendor directory data.

        Raises:
            DataLoadError: If the file is missing or mandatory columns
                           are absent.
        """
        file_path = self._data_dir / "vendor_data.csv"
        dataset_name = "vendor_data"

        df = self._read_csv(file_path, dataset_name)
        self._validate_schema(df, VENDOR_REQUIRED_COLUMNS, dataset_name)

        self._logger.info(
            "Loaded %s — %d rows, %d columns",
            dataset_name,
            len(df),
            len(df.columns),
        )
        return df

    def load_employee_data(self) -> pd.DataFrame:
        """Load and validate ``employee_data.csv``.

        Returns:
            pd.DataFrame: Validated employee/agent roster with parsed dates.

        Raises:
            DataLoadError: If the file is missing or mandatory columns
                           are absent.
        """
        file_path = self._data_dir / "employee_data.csv"
        dataset_name = "employee_data"

        df = self._read_csv(file_path, dataset_name)
        self._validate_schema(df, EMPLOYEE_REQUIRED_COLUMNS, dataset_name)
        df = self._parse_dates(df, _EMPLOYEE_DATE_COLUMNS, dataset_name)

        self._logger.info(
            "Loaded %s — %d rows, %d columns",
            dataset_name,
            len(df),
            len(df.columns),
        )
        return df

    def load_all(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Convenience method — load all three datasets in one call.

        Returns:
            A 3-tuple of ``(insurance_df, vendor_df, employee_df)``.

        Raises:
            DataLoadError: If any file is missing or validation fails.
        """
        insurance_df = self.load_insurance_data()
        vendor_df = self.load_vendor_data()
        employee_df = self.load_employee_data()
        return insurance_df, vendor_df, employee_df

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_csv(self, file_path: Path, dataset_name: str) -> pd.DataFrame:
        """Read a CSV file into a DataFrame, checking existence first.

        Args:
            file_path:    Absolute or relative path to the CSV.
            dataset_name: Human-readable name for error messages.

        Returns:
            pd.DataFrame: Raw DataFrame read from disk.

        Raises:
            DataLoadError: If the file does not exist or cannot be read.
        """
        if not file_path.exists():
            raise DataLoadError(
                dataset_name,
                f"File not found: {file_path}",
            )

        self._logger.debug("Reading %s from %s", dataset_name, file_path)

        try:
            df = pd.read_csv(file_path)
        except Exception as exc:
            raise DataLoadError(
                dataset_name,
                f"Failed to read CSV: {exc}",
            ) from exc

        if df.empty:
            raise DataLoadError(
                dataset_name,
                f"File is empty or contains only headers: {file_path}",
            )

        return df

    def _validate_schema(
        self,
        df: pd.DataFrame,
        expected_columns: list[str],
        dataset_name: str,
    ) -> None:
        """Validate that a DataFrame contains all mandatory columns.

        Args:
            df:               The DataFrame to validate.
            expected_columns: Column names that *must* be present.
            dataset_name:     Human-readable name for error messages.

        Raises:
            DataLoadError: If one or more required columns are missing.
        """
        actual_columns = set(df.columns)
        missing = [col for col in expected_columns if col not in actual_columns]

        if missing:
            raise DataLoadError(
                dataset_name,
                f"Missing mandatory columns: {missing}. "
                f"Found columns: {sorted(actual_columns)}",
            )

        self._logger.debug(
            "Schema validation passed for %s — all %d mandatory columns present",
            dataset_name,
            len(expected_columns),
        )

    def _parse_dates(
        self,
        df: pd.DataFrame,
        date_columns: list[str],
        dataset_name: str,
    ) -> pd.DataFrame:
        """Parse specified columns to ``datetime64`` dtype.

        Uses ``errors='coerce'`` so that unparseable values become ``NaT``
        rather than raising.  A warning is logged if any ``NaT`` values
        are introduced.

        Args:
            df:           The DataFrame to modify (a copy is returned).
            date_columns: Column names to convert.
            dataset_name: Human-readable name for log messages.

        Returns:
            pd.DataFrame: DataFrame with date columns parsed.
        """
        df = df.copy()

        for col in date_columns:
            if col not in df.columns:
                # Column is not mandatory — skip silently
                continue

            before_null_count = df[col].isna().sum()
            df[col] = pd.to_datetime(df[col], errors="coerce")
            after_null_count = df[col].isna().sum()

            new_nulls = after_null_count - before_null_count
            if new_nulls > 0:
                self._logger.warning(
                    "%s: %d unparseable values coerced to NaT in column '%s'",
                    dataset_name,
                    new_nulls,
                    col,
                )
            else:
                self._logger.debug(
                    "%s: Parsed column '%s' to datetime64",
                    dataset_name,
                    col,
                )

        return df
