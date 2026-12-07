"""Regression tests for the final evidence archive's identity-key guard."""

import pytest

from scripts.package_final_evidence import _is_identity_key


@pytest.mark.parametrize(
    "column",
    ["subject_id", "SubjectID", "participant_identifier", "mean_patient_id_hash"],
)
def test_identity_key_guard_rejects_direct_or_embedded_identifiers(column):
    assert _is_identity_key(column)


@pytest.mark.parametrize(
    "column",
    ["patients_with_windows", "valid_window_count", "mean_patient_coverage"],
)
def test_identity_key_guard_allows_aggregate_counts(column):
    assert not _is_identity_key(column)
