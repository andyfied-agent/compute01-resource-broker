"""Scheduler module for task orchestration."""
from .epoch_manager import EpochManager
from .handlers import (
    CodingHandler,
    HandlerResult,
    ReviewHandler,
    TaskHandler,
    VisionHandler,
    get_handler_for_task,
)
from .model_profiles import ModelProfileError, P40ModelProfileController
from .policies import DailyDispatchPolicy, ScheduleWindow, TaskMode, get_dispatch_policy
from .quality import ImageQualityGate, QualityAssessment
from .resource_records import (
    ATTEMPT_STATES,
    EVENT_TYPES,
    JOB_STATES,
    RESIDENCY_STATES,
    RESOURCE_P40,
    ResidencyRecord,
    ResourceEvent,
    ResourceRecordError,
    ResourceRecordStore,
)
from .review import VisionReviewService
from .scheduler import Scheduler, SchedulerConfig
from .storage import StorageContract
from .workers import WorkerProfile, WorkerRegistry, WorkerStatus, initialize_workers

__all__ = [
    # Durable resource records
    "ATTEMPT_STATES",
    "EVENT_TYPES",
    "JOB_STATES",
    "RESIDENCY_STATES",
    "RESOURCE_P40",
    "CodingHandler",
    # Dispatch policies
    "DailyDispatchPolicy",
    "EpochManager",
    "HandlerResult",
    "ImageQualityGate",
    "ModelProfileError",
    "P40ModelProfileController",
    "QualityAssessment",
    "ResidencyRecord",
    "ResourceEvent",
    "ResourceRecordError",
    "ResourceRecordStore",
    "ReviewHandler",
    "ScheduleWindow",
    # Core scheduler
    "Scheduler",
    "SchedulerConfig",
    # Storage contract
    "StorageContract",
    # Handlers
    "TaskHandler",
    "TaskMode",
    "VisionHandler",
    "VisionReviewService",
    "WorkerProfile",
    # Worker registry
    "WorkerRegistry",
    "WorkerStatus",
    "get_dispatch_policy",
    "get_handler_for_task",
    "initialize_workers",
]
