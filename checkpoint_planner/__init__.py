"""Accelerator preemption checkpoint recovery planner.

The package is a deterministic, standard-library-only planner and fault
drill.  It does not load model weights, contact a GPU cluster, or perform
real network uploads.  The protocols and capacity budgets are executable
models for validating checkpoint generation, lease fencing and recovery SLOs.
"""

from .models import (
    BudgetConfig,
    CheckpointManifest,
    DrillConfig,
    Gang,
    GangMember,
    GangStatus,
    LeaseToken,
    RecoveryPlan,
    RecoveryTiming,
    ShardArtifact,
    ShardKind,
    ShardSpec,
    UploadSession,
    UploadStatus,
)
from .fencing import LeaseAuthority, FenceError
from .checkpoint_store import CheckpointStore, CheckpointError, IncompleteCheckpointError
from .gang import GangCoordinator, GangError
from .recovery import RecoveryPlanner, throughput_ratio, audit_manifest
from .drill import run_double_preemption_drill, run_drill_cycles
from .fleet import run_fleet_benchmark, FleetConfig
from .budget import BoundedMetadataCache, TokenBucket, transfer_seconds

__version__ = "1.0.0"

__all__ = [
    "BudgetConfig",
    "CheckpointManifest",
    "DrillConfig",
    "Gang",
    "GangMember",
    "GangStatus",
    "LeaseToken",
    "RecoveryPlan",
    "RecoveryTiming",
    "ShardArtifact",
    "ShardKind",
    "ShardSpec",
    "UploadSession",
    "UploadStatus",
    "LeaseAuthority",
    "FenceError",
    "CheckpointStore",
    "CheckpointError",
    "IncompleteCheckpointError",
    "GangCoordinator",
    "GangError",
    "RecoveryPlanner",
    "throughput_ratio",
    "audit_manifest",
    "BoundedMetadataCache",
    "TokenBucket",
    "transfer_seconds",
    "run_double_preemption_drill",
    "run_drill_cycles",
    "run_fleet_benchmark",
    "FleetConfig",
    "__version__",
]
