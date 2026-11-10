"""Tests for the task-class policy table."""
import pytest

import task_policy as tp


def test_brand_copy_is_cloud_only():
    # Arrange / Act
    spec = tp.resolve("brand_copy")
    # Assert
    assert spec.primary == "cloud"
    assert spec.local_allowed is False


def test_mechanical_classes_are_local_first():
    # Arrange / Act / Assert
    for task in ("classify", "extract", "embed", "rerank", "vision"):
        assert tp.resolve(task).primary == "local", task


def test_employer_facing_mechanical_classes_never_go_local():
    # Arrange / Act / Assert
    for task in ("extract_cloud", "ocr"):
        spec = tp.resolve(task)
        assert (spec.primary, spec.local_allowed) == ("cloud", False), task


def test_client_timeouts_exceed_worst_measured_failover():
    # Arrange: worst observed local-down -> cloud failover was 15.8 s.
    worst_failover = 15.8
    # Act / Assert
    assert tp.resolve("classify").timeout > worst_failover
    assert tp.resolve("extract").timeout > tp.resolve("classify").timeout


def test_unknown_task_class_raises_instead_of_defaulting():
    # Arrange / Act / Assert
    with pytest.raises(tp.UnknownTaskClass):
        tp.resolve("clasify")


def test_policy_records_are_frozen():
    # Arrange
    spec = tp.resolve("classify")
    # Act / Assert
    with pytest.raises(Exception):
        spec.timeout = 1
