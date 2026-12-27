"""Tests for the durable P40 resource lease boundary."""

from datetime import datetime, timedelta, timezone

import pytest

from gtx_broker.resource_lease import (
    LeaseBusyError,
    LeaseNotFoundError,
    P40LeaseManager,
    ResourceDrainingError,
    UnsupportedResourceError,
)
from second_shift.state import StateFile

UTC = timezone.utc


def test_acquire_persists_p40_lease(tmp_path):
    state = StateFile(str(tmp_path))
    manager = P40LeaseManager(state)
    acquired_at = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)

    lease = manager.acquire(
        owner="telegram-image",
        task_id="image-001",
        task_kind="image_generation",
        now=acquired_at,
        ttl=timedelta(seconds=30),
    )

    assert lease.resource == "gpu:p40"
    assert lease.owner == "telegram-image"
    assert lease.task_id == "image-001"
    assert lease.task_kind == "image_generation"
    assert lease.acquired_at == acquired_at
    assert lease.expires_at == acquired_at + timedelta(seconds=30)
    assert P40LeaseManager(state).current(now=acquired_at) == lease


def test_active_lease_blocks_second_owner_until_release(tmp_path):
    state = StateFile(str(tmp_path))
    manager = P40LeaseManager(state)
    acquired_at = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)
    first = manager.acquire(
        owner="qwen",
        task_id="coding-001",
        task_kind="coding",
        now=acquired_at,
        ttl=timedelta(minutes=1),
    )

    with pytest.raises(LeaseBusyError) as error:
        P40LeaseManager(state).acquire(
            owner="comfyui",
            task_id="image-001",
            task_kind="image_generation",
            now=acquired_at + timedelta(seconds=1),
        )

    assert error.value.lease == first
    manager.release(first.lease_id, now=acquired_at + timedelta(seconds=2))
    second = P40LeaseManager(state).acquire(
        owner="comfyui",
        task_id="image-001",
        task_kind="image_generation",
        now=acquired_at + timedelta(seconds=3),
    )
    assert second.lease_id != first.lease_id


def test_expired_lease_is_recovered_before_new_acquisition(tmp_path):
    state = StateFile(str(tmp_path))
    manager = P40LeaseManager(state)
    acquired_at = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)
    manager.acquire(
        owner="qwen",
        task_id="coding-001",
        task_kind="coding",
        now=acquired_at,
        ttl=timedelta(seconds=10),
    )

    replacement = manager.acquire(
        owner="vision",
        task_id="vision-001",
        task_kind="vision",
        now=acquired_at + timedelta(seconds=11),
        ttl=timedelta(seconds=20),
    )

    assert replacement.owner == "vision"
    assert P40LeaseManager(state).current(now=acquired_at + timedelta(seconds=11)) == replacement
    assert [event["event"] for event in manager.events()] == [
        "acquired", "expired", "acquired"
    ]


def test_renew_extends_expiry_and_stale_release_cannot_clear_replacement(tmp_path):
    state = StateFile(str(tmp_path))
    manager = P40LeaseManager(state)
    acquired_at = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)
    first = manager.acquire(
        owner="qwen",
        task_id="coding-001",
        task_kind="coding",
        now=acquired_at,
        ttl=timedelta(seconds=5),
    )

    renewed = manager.renew(
        first.lease_id,
        now=acquired_at + timedelta(seconds=2),
        ttl=timedelta(seconds=20),
    )
    assert renewed.expires_at == acquired_at + timedelta(seconds=22)

    manager.release(renewed.lease_id, now=acquired_at + timedelta(seconds=3))
    replacement = manager.acquire(
        owner="comfyui",
        task_id="image-001",
        task_kind="image_generation",
        now=acquired_at + timedelta(seconds=4),
    )
    with pytest.raises(LeaseNotFoundError):
        manager.release(first.lease_id, now=acquired_at + timedelta(seconds=5))
    assert manager.current(now=acquired_at + timedelta(seconds=5)) == replacement


def test_draining_blocks_new_work_but_allows_active_release(tmp_path):
    state = StateFile(str(tmp_path))
    manager = P40LeaseManager(state)
    acquired_at = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)
    manager.set_draining(True, actor="operator", now=acquired_at, reason="maintenance")

    with pytest.raises(ResourceDrainingError):
        manager.acquire(
            owner="qwen",
            task_id="coding-001",
            task_kind="coding",
            now=acquired_at + timedelta(seconds=1),
        )

    manager.set_draining(False, actor="operator", now=acquired_at + timedelta(seconds=2))
    lease = manager.acquire(
        owner="qwen",
        task_id="coding-001",
        task_kind="coding",
        now=acquired_at + timedelta(seconds=3),
    )
    manager.set_draining(True, actor="operator", now=acquired_at + timedelta(seconds=4))
    manager.release(lease.lease_id, now=acquired_at + timedelta(seconds=5))
    assert manager.is_draining()
    assert manager.current(now=acquired_at + timedelta(seconds=5)) is None


def test_explicit_recovery_clears_expired_lease(tmp_path):
    state = StateFile(str(tmp_path))
    manager = P40LeaseManager(state)
    acquired_at = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)
    manager.acquire(
        owner="qwen",
        task_id="coding-001",
        task_kind="coding",
        now=acquired_at,
        ttl=timedelta(seconds=5),
    )

    assert not manager.recover(now=acquired_at + timedelta(seconds=4))
    assert manager.recover(now=acquired_at + timedelta(seconds=6))
    assert manager.current(now=acquired_at + timedelta(seconds=6)) is None
    assert manager.events()[-1]["reason"] == "recovery_scan"


def test_v100_is_outside_the_p40_lease_boundary(tmp_path):
    state = StateFile(str(tmp_path))
    manager = P40LeaseManager(state)

    with pytest.raises(UnsupportedResourceError):
        manager.acquire(
            owner="v100-client",
            task_id="v100-001",
            task_kind="coding",
            resource="gpu:v100",
        )

    assert state.get_registry() == {}


def test_concurrent_acquisition_allows_one_lease(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    acquired_at = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)
    barrier = Barrier(2)

    def attempt(owner):
        manager = P40LeaseManager(StateFile(str(tmp_path)))
        barrier.wait()
        try:
            return ("acquired", manager.acquire(
                owner=owner,
                task_id=f"{owner}-001",
                task_kind="coding",
                now=acquired_at,
            ))
        except LeaseBusyError:
            return ("busy", None)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, ["qwen-a", "qwen-b"]))

    assert [status for status, _ in results].count("acquired") == 1
    assert [status for status, _ in results].count("busy") == 1


def test_implicit_acquire_time_is_sampled_after_lock_wait(tmp_path):
    from threading import Event, Thread
    from time import sleep

    state = StateFile(str(tmp_path))
    manager = P40LeaseManager(state)
    lock_held = Event()

    def hold_state_lock():
        with state._locked("w"):
            lock_held.set()
            sleep(0.20)

    holder = Thread(target=hold_state_lock)
    holder.start()
    assert lock_held.wait(timeout=2)
    before = datetime.now(UTC)

    lease = manager.acquire(
        owner="after-lock",
        task_id="ttl-001",
        task_kind="coding",
        ttl=timedelta(milliseconds=100),
    )
    holder.join(timeout=2)
    after = datetime.now(UTC)

    assert lease.acquired_at >= before + timedelta(milliseconds=150)
    assert lease.expires_at > after


def test_expired_recovery_persists_before_draining_rejection(tmp_path):
    state = StateFile(str(tmp_path))
    manager = P40LeaseManager(state)
    acquired_at = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)
    manager.acquire(
        owner="old",
        task_id="old-task",
        task_kind="coding",
        now=acquired_at,
        ttl=timedelta(seconds=1),
    )
    manager.set_draining(True, actor="operator", now=acquired_at)

    with pytest.raises(ResourceDrainingError):
        manager.acquire(
            owner="new",
            task_id="new-task",
            task_kind="vision",
            now=acquired_at + timedelta(seconds=2),
        )

    resource_state = state.get_registry()["resource_leases"]["resources"]["gpu:p40"]
    assert resource_state["active"] is None
    assert resource_state["events"][-1]["event"] == "expired"
    assert resource_state["events"][-1]["reason"] == "ttl_elapsed"
