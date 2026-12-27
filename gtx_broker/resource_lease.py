"""Durable exclusive resource leases for the Compute01 P40.

This module is an offline admission boundary. It persists lease state through the
existing process-safe :class:`second_shift.state.StateFile`; it does not start,
stop, or inspect live GPU services.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from second_shift.state import StateFile

P40_RESOURCE = "gpu:p40"
_LEASE_REGISTRY = "resource_leases"
_SCHEMA_VERSION = 1
_MAX_EVENTS = 100


class ResourceLeaseError(RuntimeError):
    """Base class for lease admission failures."""


class UnsupportedResourceError(ResourceLeaseError):
    """Raised when a caller attempts to use a resource outside this boundary."""


class LeaseBusyError(ResourceLeaseError):
    """Raised when another non-expired lease owns the P40."""

    def __init__(self, lease: P40Lease) -> None:
        self.lease = lease
        super().__init__(
            f"{lease.resource} is held by {lease.owner!r} for task {lease.task_id!r}"
        )


class ResourceDrainingError(ResourceLeaseError):
    """Raised when new work is rejected while the resource drains."""


class LeaseNotFoundError(ResourceLeaseError):
    """Raised when a lease operation does not name the active lease."""


class LeaseExpiredError(ResourceLeaseError):
    """Raised when a caller attempts to renew or release an expired lease."""


@dataclass(frozen=True)
class P40Lease:
    """An exclusive, renewable lease for the P40 resource."""

    resource: str
    lease_id: str
    owner: str
    task_id: str
    task_kind: str
    acquired_at: datetime
    expires_at: datetime
    last_renewed_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource": self.resource,
            "lease_id": self.lease_id,
            "owner": self.owner,
            "task_id": self.task_id,
            "task_kind": self.task_kind,
            "acquired_at": self.acquired_at.isoformat(),
            "expires_at": self.expires_at.isoformat(),
            "last_renewed_at": self.last_renewed_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> P40Lease:
        return cls(
            resource=data["resource"],
            lease_id=data["lease_id"],
            owner=data["owner"],
            task_id=data["task_id"],
            task_kind=data["task_kind"],
            acquired_at=_parse_timestamp(data["acquired_at"]),
            expires_at=_parse_timestamp(data["expires_at"]),
            last_renewed_at=_parse_timestamp(data["last_renewed_at"]),
        )


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("lease timestamps must include a timezone")
    return parsed.astimezone(timezone.utc)


def _utc_now(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        raise ValueError("now must include a timezone")
    return value.astimezone(timezone.utc)


def _validate_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _validate_ttl(ttl: timedelta) -> None:
    if not isinstance(ttl, timedelta) or ttl <= timedelta(0):
        raise ValueError("ttl must be a positive timedelta")


class P40LeaseManager:
    """Atomically manage the durable lease for ``gpu:p40``."""

    resource = P40_RESOURCE

    def __init__(self, state: StateFile) -> None:
        self.state = state

    def _validate_resource(self, resource: str) -> None:
        if resource != self.resource:
            raise UnsupportedResourceError(
                f"resource {resource!r} is outside the P40 lease boundary"
            )

    @staticmethod
    def _resource_state(registry: dict[str, Any]) -> dict[str, Any]:
        root = registry.setdefault(
            _LEASE_REGISTRY,
            {"version": _SCHEMA_VERSION, "resources": {}},
        )
        if root.get("version") != _SCHEMA_VERSION:
            raise ResourceLeaseError("unsupported resource lease registry version")
        resources = root.setdefault("resources", {})
        return resources.setdefault(
            P40_RESOURCE,
            {"draining": False, "active": None, "events": []},
        )

    @staticmethod
    def _append_event(
        state: dict[str, Any],
        *,
        event: str,
        at: datetime,
        lease: P40Lease | None = None,
        actor: str | None = None,
        reason: str | None = None,
    ) -> None:
        record: dict[str, Any] = {
            "event": event,
            "at": at.isoformat(),
            "resource": P40_RESOURCE,
        }
        if lease is not None:
            record.update(
                {
                    "lease_id": lease.lease_id,
                    "owner": lease.owner,
                    "task_id": lease.task_id,
                    "task_kind": lease.task_kind,
                }
            )
        if actor is not None:
            record["actor"] = actor
        if reason is not None:
            record["reason"] = reason
        events = state.setdefault("events", [])
        events.append(record)
        del events[:-_MAX_EVENTS]

    @staticmethod
    def _active(state: dict[str, Any]) -> P40Lease | None:
        active = state.get("active")
        return P40Lease.from_dict(active) if active else None

    def acquire(
        self,
        *,
        owner: str,
        task_id: str,
        task_kind: str,
        now: datetime | None = None,
        ttl: timedelta = timedelta(minutes=5),
        resource: str = P40_RESOURCE,
    ) -> P40Lease:
        """Acquire the P40 if it is free, recovering an expired lease first."""
        self._validate_resource(resource)
        _validate_text("owner", owner)
        _validate_text("task_id", task_id)
        _validate_text("task_kind", task_kind)
        _validate_ttl(ttl)
        explicit_now = _utc_now(now) if now is not None else None
        result: dict[str, P40Lease] = {}
        denial: dict[str, ResourceLeaseError] = {}

        def mutate(registry: dict[str, Any], ledger: list[dict[str, Any]]):
            acquired_at = explicit_now or datetime.now(timezone.utc)
            state = self._resource_state(registry)
            active = self._active(state)
            if active and active.expires_at <= acquired_at:
                self._append_event(
                    state,
                    event="expired",
                    at=acquired_at,
                    lease=active,
                    reason="ttl_elapsed",
                )
                state["active"] = None
                active = None
            if state.get("draining"):
                denial["error"] = ResourceDrainingError(f"{self.resource} is draining")
                return registry, ledger
            if active is not None:
                denial["error"] = LeaseBusyError(active)
                return registry, ledger

            lease = P40Lease(
                resource=self.resource,
                lease_id=uuid.uuid4().hex,
                owner=owner,
                task_id=task_id,
                task_kind=task_kind,
                acquired_at=acquired_at,
                expires_at=acquired_at + ttl,
                last_renewed_at=acquired_at,
            )
            state["active"] = lease.to_dict()
            self._append_event(state, event="acquired", at=acquired_at, lease=lease)
            result["lease"] = lease
            return registry, ledger

        self.state.update_state(mutate)
        if "error" in denial:
            raise denial["error"]
        return result["lease"]

    def current(self, *, now: datetime | None = None) -> P40Lease | None:
        """Return the active non-expired lease without mutating state."""
        registry = self.state.get_registry()
        observed_at = _utc_now(now) if now is not None else datetime.now(timezone.utc)
        state = self._resource_state(registry)
        active = self._active(state)
        if active is None or active.expires_at <= observed_at:
            return None
        return active

    def renew(
        self,
        lease_id: str,
        *,
        now: datetime | None = None,
        ttl: timedelta = timedelta(minutes=5),
    ) -> P40Lease:
        """Renew the active lease, rejecting stale or expired lease IDs."""
        _validate_text("lease_id", lease_id)
        _validate_ttl(ttl)
        explicit_now = _utc_now(now) if now is not None else None
        result: dict[str, P40Lease] = {}

        def mutate(registry: dict[str, Any], ledger: list[dict[str, Any]]):
            renewed_at = explicit_now or datetime.now(timezone.utc)
            state = self._resource_state(registry)
            active = self._active(state)
            if active is None or active.lease_id != lease_id:
                raise LeaseNotFoundError(f"unknown P40 lease {lease_id!r}")
            if active.expires_at <= renewed_at:
                raise LeaseExpiredError(f"P40 lease {lease_id!r} expired")
            renewed = P40Lease(
                resource=active.resource,
                lease_id=active.lease_id,
                owner=active.owner,
                task_id=active.task_id,
                task_kind=active.task_kind,
                acquired_at=active.acquired_at,
                expires_at=renewed_at + ttl,
                last_renewed_at=renewed_at,
            )
            state["active"] = renewed.to_dict()
            self._append_event(state, event="renewed", at=renewed_at, lease=renewed)
            result["lease"] = renewed
            return registry, ledger

        self.state.update_state(mutate)
        return result["lease"]

    def release(
        self,
        lease_id: str,
        *,
        now: datetime | None = None,
        reason: str = "released",
    ) -> P40Lease:
        """Release only the currently active lease named by ``lease_id``."""
        _validate_text("lease_id", lease_id)
        _validate_text("reason", reason)
        explicit_now = _utc_now(now) if now is not None else None
        result: dict[str, P40Lease] = {}

        def mutate(registry: dict[str, Any], ledger: list[dict[str, Any]]):
            released_at = explicit_now or datetime.now(timezone.utc)
            state = self._resource_state(registry)
            active = self._active(state)
            if active is None or active.lease_id != lease_id:
                raise LeaseNotFoundError(f"unknown P40 lease {lease_id!r}")
            if active.expires_at <= released_at:
                raise LeaseExpiredError(f"P40 lease {lease_id!r} expired")
            state["active"] = None
            self._append_event(
                state,
                event="released",
                at=released_at,
                lease=active,
                reason=reason,
            )
            result["lease"] = active
            return registry, ledger

        self.state.update_state(mutate)
        return result["lease"]

    def recover(self, *, now: datetime | None = None) -> bool:
        """Clear an expired lease and record the recovery event, if present."""
        explicit_now = _utc_now(now) if now is not None else None
        result = {"recovered": False}

        def mutate(registry: dict[str, Any], ledger: list[dict[str, Any]]):
            recovered_at = explicit_now or datetime.now(timezone.utc)
            state = self._resource_state(registry)
            active = self._active(state)
            if active is not None and active.expires_at <= recovered_at:
                state["active"] = None
                self._append_event(
                    state,
                    event="expired",
                    at=recovered_at,
                    lease=active,
                    reason="recovery_scan",
                )
                result["recovered"] = True
            return registry, ledger

        self.state.update_state(mutate)
        return result["recovered"]

    def set_draining(
        self,
        draining: bool,
        *,
        actor: str,
        now: datetime | None = None,
        reason: str = "",
    ) -> bool:
        """Persist whether new P40 work must be rejected while current work drains."""
        if not isinstance(draining, bool):
            raise TypeError("draining must be a bool")
        _validate_text("actor", actor)
        if reason:
            _validate_text("reason", reason)
        explicit_now = _utc_now(now) if now is not None else None

        def mutate(registry: dict[str, Any], ledger: list[dict[str, Any]]):
            changed_at = explicit_now or datetime.now(timezone.utc)
            state = self._resource_state(registry)
            old = bool(state.get("draining", False))
            state["draining"] = draining
            if old != draining:
                self._append_event(
                    state,
                    event="draining_enabled" if draining else "draining_disabled",
                    at=changed_at,
                    actor=actor,
                    reason=reason or None,
                )
            return registry, ledger

        self.state.update_state(mutate)
        return draining

    def is_draining(self) -> bool:
        registry = self.state.get_registry()
        return bool(self._resource_state(registry).get("draining", False))

    def events(self) -> list[dict[str, Any]]:
        registry = self.state.get_registry()
        return list(self._resource_state(registry).get("events", []))
