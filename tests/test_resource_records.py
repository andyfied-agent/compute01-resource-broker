"""Tests for durable job, attempt, residency, and resource-event records."""

from datetime import datetime, timezone

import pytest

from gtx_broker.resource_lease import P40Lease
from gtx_broker.scheduler import (
    ATTEMPT_STATES,
    EVENT_TYPES,
    JOB_STATES,
    ResourceRecordStore,
    Scheduler,
    SchedulerConfig,
)
from gtx_broker.scheduler.migrations import MigrationRunner

UTC = timezone.utc


def test_resource_lifecycle_contract_names_are_stable():
    assert {"queued", "running", "succeeded", "failed", "cancelled"} <= JOB_STATES
    assert {"started", "succeeded", "failed", "cancelled"} <= ATTEMPT_STATES
    assert {
        "job_submitted",
        "job_queued",
        "attempt_started",
        "lease_acquired",
        "lease_released",
        "residency_changed",
        "queue_reconciled",
    } <= EVENT_TYPES


def test_scheduler_and_migration_connections_enforce_foreign_keys(tmp_path):
    db_path = tmp_path / "tasks.db"
    scheduler = Scheduler(SchedulerConfig(db_path=str(db_path)))
    scheduler_connection = scheduler._get_connection()
    migration_connection = MigrationRunner(str(db_path))._get_connection()
    try:
        assert scheduler_connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert migration_connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        scheduler_connection.close()
        migration_connection.close()


def test_resource_records_persist_with_scheduler_job(tmp_path):
    db_path = tmp_path / "tasks.db"
    config = SchedulerConfig(db_path=str(db_path))
    scheduler = Scheduler(config)
    job_id = "job-resource-records-001"

    assert scheduler.add_task(job_id, "coding", {"prompt": "test"})
    assert scheduler.claim_task(job_id) is not None
    assert scheduler.start_task(job_id, "p40-coding", "qwen4-256k")

    connection = scheduler._get_connection()
    attempt_id = connection.execute(
        "SELECT id FROM task_attempts WHERE task_id = ? ORDER BY id DESC LIMIT 1",
        (job_id,),
    ).fetchone()["id"]
    connection.close()

    store = ResourceRecordStore(scheduler)
    occurred_at = datetime(2026, 12, 27, 11, 0, tzinfo=UTC)
    store.record_event(
        job_id=job_id,
        attempt_id=attempt_id,
        lease_id="lease-001",
        resource="gpu:p40",
        event_type="lease_acquired",
        to_state="running",
        occurred_at=occurred_at,
        details={"owner": "coding"},
    )
    store.record_residency(
        job_id=job_id,
        attempt_id=attempt_id,
        resource="gpu:p40",
        state="qwen_loaded",
        model_profile="qwen4-256k",
        started_at=occurred_at,
    )

    reopened = Scheduler(config)
    lease = P40Lease(
        resource="gpu:p40",
        lease_id="lease-001",
        owner="coding",
        task_id=job_id,
        task_kind="coding",
        acquired_at=occurred_at,
        expires_at=datetime(2026, 12, 27, 11, 5, tzinfo=UTC),
        last_renewed_at=occurred_at,
    )
    status = ResourceRecordStore(reopened).get_job_status(
        job_id,
        active_lease=lease.to_dict(),
    )

    assert status["job_id"] == job_id
    assert status["state"] == "running"
    assert status["attempt"]["attempt_id"] == attempt_id
    assert status["current_owner"] == "coding"
    assert status["lease_id"] == "lease-001"
    assert status["residency"]["state"] == "qwen_loaded"
    assert status["events"][0]["event_type"] == "lease_acquired"


def test_queue_status_projects_depth_position_and_active_lease(tmp_path):
    scheduler = Scheduler(SchedulerConfig(db_path=str(tmp_path / "tasks.db")))
    scheduler.add_task("job-high", "coding", {}, priority=10)
    scheduler.add_task("job-low", "vision", {}, priority=1)

    status = ResourceRecordStore(scheduler).get_queue_status(
        active_lease={
            "job_id": "job-high",
            "lease_id": "lease-active",
            "owner": "coding",
            "expires_at": "2026-12-27T11:05:00+00:00",
        }
    )

    assert status["queue_depth"] == 2
    assert status["current_owner"] == "coding"
    assert status["lease_id"] == "lease-active"
    assert [job["job_id"] for job in status["jobs"]] == ["job-high", "job-low"]
    assert status["jobs"][0]["queue_position"] == 1
    assert status["jobs"][1]["queue_position"] == 2
    assert status["jobs"][0]["lease_id"] == "lease-active"
    assert status["jobs"][1]["lease_id"] is None
    assert status["jobs"][1]["current_owner"] is None


def test_queue_status_limit_zero_preserves_actual_depth(tmp_path):
    scheduler = Scheduler(SchedulerConfig(db_path=str(tmp_path / "tasks.db")))
    scheduler.add_task("job-one", "coding", {})
    scheduler.add_task("job-two", "vision", {})

    status = ResourceRecordStore(scheduler).get_queue_status(limit=0)

    assert status["queue_depth"] == 2
    assert status["jobs"] == []


def test_resource_records_reject_unknown_jobs_and_unsupported_contract_values(tmp_path):
    scheduler = Scheduler(SchedulerConfig(db_path=str(tmp_path / "tasks.db")))
    scheduler.add_task("job-known", "coding", {})
    store = ResourceRecordStore(scheduler)

    with pytest.raises(ValueError, match="unknown job"):
        store.record_event(
            job_id="job-missing",
            attempt_id=None,
            lease_id=None,
            resource="gpu:p40",
            event_type="lease_acquired",
        )
    with pytest.raises(ValueError, match="unsupported resource"):
        store.record_event(
            job_id="job-known",
            attempt_id=None,
            lease_id=None,
            resource="gpu:v100",
            event_type="lease_acquired",
        )
    with pytest.raises(ValueError, match="unsupported resource event"):
        store.record_event(
            job_id="job-known",
            attempt_id=None,
            lease_id=None,
            resource="gpu:p40",
            event_type="made_up",
        )
