"""Durable resource records and queue-facing status projections.

The scheduler's ``tasks`` table remains the authoritative job queue. This module
adds only resource-specific events and model-residency records to the same
SQLite database; it does not create a second queue or invoke live services.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

RESOURCE_P40 = "gpu:p40"
SUPPORTED_RESOURCES = frozenset({RESOURCE_P40})
JOB_STATES = frozenset(
    {
        "queued",
        "claimed",
        "running",
        "succeeded",
        "failed",
        "cancelled",
        "retry_wait",
        "expired",
    }
)
ATTEMPT_STATES = frozenset({"started", "succeeded", "failed", "cancelled", "expired"})
EVENT_TYPES = frozenset(
    {
        "job_submitted",
        "job_queued",
        "job_admitted",
        "attempt_started",
        "attempt_succeeded",
        "attempt_failed",
        "attempt_retry_scheduled",
        "lease_acquired",
        "lease_renewed",
        "lease_released",
        "lease_expired",
        "drain_enabled",
        "drain_disabled",
        "job_cancelled",
        "job_failed",
        "job_recovered",
        "residency_changed",
        "queue_reconciled",
    }
)
RESIDENCY_STATES = frozenset(
    {
        "unknown",
        "qwen_loaded",
        "qwen_released",
        "comfyui_loaded",
        "comfyui_released",
    }
)


class ResourceRecordError(ValueError):
    """Raised when a resource record violates the durable contract."""


@dataclass(frozen=True)
class ResourceEvent:
    """A durable resource-related event correlated to a scheduler job."""

    event_id: int
    job_id: str
    attempt_id: int | None
    lease_id: str | None
    resource: str
    event_type: str
    from_state: str | None
    to_state: str | None
    details: dict[str, Any]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "job_id": self.job_id,
            "attempt_id": self.attempt_id,
            "lease_id": self.lease_id,
            "resource": self.resource,
            "event_type": self.event_type,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "details": self.details,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class ResidencyRecord:
    """A durable model/service residency observation."""

    residency_id: int
    job_id: str
    attempt_id: int | None
    resource: str
    state: str
    model_profile: str | None
    started_at: str
    ended_at: str | None
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "residency_id": self.residency_id,
            "job_id": self.job_id,
            "attempt_id": self.attempt_id,
            "resource": self.resource,
            "state": self.state,
            "model_profile": self.model_profile,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "details": self.details,
        }


def _timestamp(value: datetime | None) -> str:
    if value is None:
        value = datetime.now(timezone.utc)
    elif value.tzinfo is None:
        raise ResourceRecordError("timestamps must include a timezone")
    return value.astimezone(timezone.utc).isoformat()


def _details(value: Mapping[str, Any] | None) -> str:
    if value is None:
        return "{}"
    try:
        return json.dumps(dict(value), sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ResourceRecordError("details must be JSON serializable") from exc


def _load_details(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ResourceRecordError("stored resource details are invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise ResourceRecordError("stored resource details must be an object")
    return parsed


class ResourceRecordStore:
    """Persist resource events and project scheduler state into one status view."""

    def __init__(self, scheduler: Any) -> None:
        self.scheduler = scheduler

    def _connection(self) -> sqlite3.Connection:
        return self.scheduler._get_connection()

    @staticmethod
    def _validate_job_id(job_id: str) -> None:
        if not isinstance(job_id, str) or not job_id.strip():
            raise ResourceRecordError("job_id must be a non-empty string")

    @staticmethod
    def _validate_attempt_id(attempt_id: int | None) -> None:
        if attempt_id is not None and (isinstance(attempt_id, bool) or attempt_id < 1):
            raise ResourceRecordError("attempt_id must be a positive integer")

    @staticmethod
    def _validate_resource(resource: str) -> None:
        if resource not in SUPPORTED_RESOURCES:
            raise ResourceRecordError(f"unsupported resource: {resource}")

    @staticmethod
    def _validate_lease_id(lease_id: str | None) -> None:
        if lease_id is not None and (not isinstance(lease_id, str) or not lease_id.strip()):
            raise ResourceRecordError("lease_id must be a non-empty string when provided")

    def _ensure_job_and_attempt(
        self,
        connection: sqlite3.Connection,
        job_id: str,
        attempt_id: int | None,
    ) -> None:
        job = connection.execute(
            "SELECT 1 FROM tasks WHERE id = ?", (job_id,)
        ).fetchone()
        if job is None:
            raise ResourceRecordError(f"unknown job: {job_id}")
        if attempt_id is not None:
            attempt = connection.execute(
                "SELECT 1 FROM task_attempts WHERE id = ? AND task_id = ?",
                (attempt_id, job_id),
            ).fetchone()
            if attempt is None:
                raise ResourceRecordError(
                    f"attempt {attempt_id} does not belong to job {job_id}"
                )

    def record_event(
        self,
        *,
        job_id: str,
        attempt_id: int | None,
        lease_id: str | None,
        resource: str,
        event_type: str,
        occurred_at: datetime | None = None,
        from_state: str | None = None,
        to_state: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ResourceEvent:
        """Persist one resource event in the scheduler database."""
        self._validate_job_id(job_id)
        self._validate_attempt_id(attempt_id)
        self._validate_lease_id(lease_id)
        self._validate_resource(resource)
        if event_type not in EVENT_TYPES:
            raise ResourceRecordError(f"unsupported resource event: {event_type}")
        created_at = _timestamp(occurred_at)
        connection = self._connection()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._ensure_job_and_attempt(connection, job_id, attempt_id)
            cursor = connection.execute(
                """
                INSERT INTO resource_events
                    (job_id, attempt_id, lease_id, resource, event_type,
                     from_state, to_state, details, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    attempt_id,
                    lease_id,
                    resource,
                    event_type,
                    from_state,
                    to_state,
                    _details(details),
                    created_at,
                ),
            )
            connection.commit()
            return ResourceEvent(
                event_id=cursor.lastrowid,
                job_id=job_id,
                attempt_id=attempt_id,
                lease_id=lease_id,
                resource=resource,
                event_type=event_type,
                from_state=from_state,
                to_state=to_state,
                details=dict(details or {}),
                created_at=created_at,
            )
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def record_residency(
        self,
        *,
        job_id: str,
        attempt_id: int | None,
        resource: str,
        state: str,
        model_profile: str | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> ResidencyRecord:
        """Persist one model/service residency interval."""
        self._validate_job_id(job_id)
        self._validate_attempt_id(attempt_id)
        self._validate_resource(resource)
        if state not in RESIDENCY_STATES:
            raise ResourceRecordError(f"unsupported residency state: {state}")
        started = _timestamp(started_at)
        ended = _timestamp(ended_at) if ended_at is not None else None
        if ended is not None and ended < started:
            raise ResourceRecordError("ended_at must not precede started_at")
        connection = self._connection()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._ensure_job_and_attempt(connection, job_id, attempt_id)
            cursor = connection.execute(
                """
                INSERT INTO resource_residency
                    (job_id, attempt_id, resource, state, model_profile,
                     started_at, ended_at, details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    attempt_id,
                    resource,
                    state,
                    model_profile,
                    started,
                    ended,
                    _details(details),
                ),
            )
            connection.commit()
            return ResidencyRecord(
                residency_id=cursor.lastrowid,
                job_id=job_id,
                attempt_id=attempt_id,
                resource=resource,
                state=state,
                model_profile=model_profile,
                started_at=started,
                ended_at=ended,
                details=dict(details or {}),
            )
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _events_from_connection(
        self,
        connection: sqlite3.Connection,
        job_id: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if limit < 1:
            return []
        rows = connection.execute(
            """
            SELECT id, job_id, attempt_id, lease_id, resource, event_type,
                   from_state, to_state, details, created_at
            FROM resource_events
            WHERE job_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (job_id, limit),
        ).fetchall()
        return [
            ResourceEvent(
                event_id=row["id"],
                job_id=row["job_id"],
                attempt_id=row["attempt_id"],
                lease_id=row["lease_id"],
                resource=row["resource"],
                event_type=row["event_type"],
                from_state=row["from_state"],
                to_state=row["to_state"],
                details=_load_details(row["details"]),
                created_at=row["created_at"],
            ).to_dict()
            for row in reversed(rows)
        ]

    def get_events(self, job_id: str, limit: int = 100) -> list[dict[str, Any]]:
        self._validate_job_id(job_id)
        connection = self._connection()
        try:
            return self._events_from_connection(connection, job_id, limit)
        finally:
            connection.close()

    def _residency_from_connection(
        self,
        connection: sqlite3.Connection,
        job_id: str,
    ) -> dict[str, Any] | None:
        row = connection.execute(
            """
            SELECT id, job_id, attempt_id, resource, state, model_profile,
                   started_at, ended_at, details
            FROM resource_residency
            WHERE job_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (job_id,),
        ).fetchone()
        if row is None:
            return None
        return ResidencyRecord(
            residency_id=row["id"],
            job_id=row["job_id"],
            attempt_id=row["attempt_id"],
            resource=row["resource"],
            state=row["state"],
            model_profile=row["model_profile"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            details=_load_details(row["details"]),
        ).to_dict()

    def get_residency(self, job_id: str) -> dict[str, Any] | None:
        self._validate_job_id(job_id)
        connection = self._connection()
        try:
            return self._residency_from_connection(connection, job_id)
        finally:
            connection.close()

    def _job_status_from_connection(
        self,
        connection: sqlite3.Connection,
        job_id: str,
        *,
        active_lease: Mapping[str, Any] | None,
        queue_depth: int | None = None,
    ) -> dict[str, Any]:
        task_row = connection.execute(
            "SELECT * FROM tasks WHERE id = ?", (job_id,)
        ).fetchone()
        if task_row is None:
            raise ResourceRecordError(f"unknown job: {job_id}")
        task = dict(task_row)
        if queue_depth is None:
            queue_depth = connection.execute(
                "SELECT COUNT(*) AS count FROM tasks WHERE state = 'queued'"
            ).fetchone()["count"]
        queue_position = None
        if task["state"] == "queued":
            queue_position = connection.execute(
                """
                SELECT COUNT(*) + 1 AS position
                FROM tasks
                WHERE state = 'queued'
                  AND (priority > ? OR (priority = ? AND (created_at < ? OR (created_at = ? AND id < ?))))
                """,
                (
                    task["priority"],
                    task["priority"],
                    task["created_at"],
                    task["created_at"],
                    job_id,
                ),
            ).fetchone()["position"]
        attempt_row = connection.execute(
            """
            SELECT id, task_id, worker_profile, model_profile, start_at,
                   end_at, result, failure_class
            FROM task_attempts
            WHERE task_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (job_id,),
        ).fetchone()
        attempt = None
        if attempt_row is not None:
            attempt = dict(attempt_row)
            attempt["attempt_id"] = attempt.pop("id")
            if attempt["result"]:
                try:
                    attempt["result"] = json.loads(attempt["result"])
                except (TypeError, ValueError):
                    pass

        lease = dict(active_lease or {})
        lease_job_id = lease.get("job_id", lease.get("task_id"))
        lease_for_job = lease if lease_job_id == job_id else {}
        return {
            "job_id": job_id,
            "state": task["state"],
            "kind": task["kind"],
            "priority": task["priority"],
            "queue_depth": queue_depth,
            "queue_position": queue_position,
            "current_owner": lease_for_job.get("owner"),
            "lease_id": lease_for_job.get("lease_id"),
            "lease_expires_at": lease_for_job.get("expires_at"),
            "attempt": attempt,
            "residency": self._residency_from_connection(connection, job_id),
            "events": self._events_from_connection(connection, job_id),
        }

    def get_job_status(
        self,
        job_id: str,
        *,
        active_lease: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Project scheduler state and resource records into one status object."""
        self._validate_job_id(job_id)
        connection = self._connection()
        try:
            connection.execute("BEGIN")
            status = self._job_status_from_connection(
                connection,
                job_id,
                active_lease=active_lease,
            )
            connection.rollback()
            return status
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get_queue_status(
        self,
        *,
        active_lease: Mapping[str, Any] | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Return one read-consistent queue and lease status projection."""
        connection = self._connection()
        try:
            connection.execute("BEGIN")
            queue_depth = connection.execute(
                "SELECT COUNT(*) AS count FROM tasks WHERE state = 'queued'"
            ).fetchone()["count"]
            jobs: list[dict[str, Any]] = []
            if limit > 0:
                rows = connection.execute(
                    """
                    SELECT id
                    FROM tasks
                    WHERE state = 'queued'
                    ORDER BY priority DESC, created_at ASC, id ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                jobs = [
                    self._job_status_from_connection(
                        connection,
                        row["id"],
                        active_lease=active_lease,
                        queue_depth=queue_depth,
                    )
                    for row in rows
                ]
            result = {
                "queue_depth": queue_depth,
                "current_owner": (active_lease or {}).get("owner"),
                "lease_id": (active_lease or {}).get("lease_id"),
                "lease_expires_at": (active_lease or {}).get("expires_at"),
                "jobs": jobs,
            }
            connection.rollback()
            return result
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
