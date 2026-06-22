"""Data validation with Great Expectations (1.x API).

Defines an expectation suite encoding our data-quality contract for the
appointment dataset and a `validate` helper that runs it against any DataFrame.
Training calls this to fail fast on bad input; tests call it directly.
"""
from __future__ import annotations

from dataclasses import dataclass

import great_expectations as gx
import pandas as pd


@dataclass
class ValidationResult:
    success: bool
    failed_expectations: list[str]
    n_records: int


def build_suite() -> gx.ExpectationSuite:
    """The data-quality contract for raw appointment records."""
    suite = gx.ExpectationSuite(name="no_show_raw_suite")

    expectations = [
        # Required columns exist
        gx.expectations.ExpectColumnToExist(column="Age"),
        gx.expectations.ExpectColumnToExist(column="No-show"),
        gx.expectations.ExpectColumnToExist(column="ScheduledDay"),
        gx.expectations.ExpectColumnToExist(column="AppointmentDay"),
        # Value ranges / domains
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="Age", min_value=0, max_value=120
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="Gender", value_set=["M", "F"]
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="No-show", value_set=["Yes", "No"]
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="SMS_received", value_set=[0, 1]
        ),
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="Scholarship", value_set=[0, 1]
        ),
        # No nulls in the label
        gx.expectations.ExpectColumnValuesToNotBeNull(column="No-show"),
    ]
    for exp in expectations:
        suite.add_expectation(exp)
    return suite


def validate(df: pd.DataFrame) -> ValidationResult:
    """Run the suite against `df` using an ephemeral GX context."""
    context = gx.get_context(mode="ephemeral")
    data_source = context.data_sources.add_pandas("pandas_runtime")
    asset = data_source.add_dataframe_asset(name="appointments")
    batch_def = asset.add_batch_definition_whole_dataframe("whole_df")
    batch = batch_def.get_batch(batch_parameters={"dataframe": df})

    suite = build_suite()
    results = batch.validate(suite)

    failed = [
        r["expectation_config"]["type"]
        for r in results.results
        if not r["success"]
    ]
    return ValidationResult(
        success=bool(results.success),
        failed_expectations=failed,
        n_records=len(df),
    )
