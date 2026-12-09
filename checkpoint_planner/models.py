"""Domain models and deterministic configuration for checkpoint recovery."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


PLANNER_NAME = "accelerator-preemption-checkpoint-planner"
RECOVERY_DEADLINE_S = 30.0
THROUGHPUT_FLOOR = 0.70
UNAFPECTED_THROUGHPUT_FLOOR = 0.95


class PlannerError(Exception):
    """Base class for planner validation and protocol errors."""


class ValidationError(PlannerError):
    """Input configuration or scenario is invalid."""


class FenceError(PlannerError):
    """A stale lease, run epoch or gang generation tried to submit."""


class CheckpointError(PlannerError):
    """Checkpoint session, manifest or storage operation failed."""


class IncompleteCheckpointError(CheckpointError):
    """A checkpoint cannot be committed because required shards are absent."""


class CheckpointIntegrityError(CheckpointError):
    """A shard or manifest failed identity, version or digest checks."""


class BudgetError(PlannerError):
    """A fixed bandwidth, concurrency or metadata budget was exceeded."""


class GangError(PlannerError):
    """A gang was not complete or its generation was stale."""


class ShardKind(str, Enum):
    PARAM = "param"
    OPTIMIZER = "optimizer"


class UploadStatus(str, Enum):
    UPLOADING = "uploading"
    COMMITTED = "committed"
    ABORTED = "aborted"
    FENCED = "fenced"


class GangStatus(str, Enum):
    FORMING = "forming"
    READY = "ready"
    ABORTED = "aborted"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint(value: Any) -> str:
    return sha256_hex(canonical_json(value).encode("utf-8"))


def deterministic_bytes(seed: str, size: int = 64) -> bytes:
    """Return deterministic synthetic shard bytes without allocating full shards."""
    if size < 0:
        raise ValidationError("synthetic byte size cannot be negative")
    output = bytearray()
    counter = 0
    while len(output) < size:
        seed_material = ("%s:%d" % (seed, counter)).encode("utf-8")
        output.extend(hashlib.sha256(seed_material).digest())
        counter += 1
    return bytes(output[:size])


@dataclass(frozen=True)
class BudgetConfig:
    """Fixed resource budgets used by the capacity model."""

    upload_bandwidth_bps: int = 128 * 1024 * 1024
    restore_bandwidth_bps: int = 256 * 1024 * 1024
    metadata_memory_bytes: int = 128 * 1024
    max_concurrent_transfers: int = 8
    max_control_rps: int = 512
    recovery_deadline_s: float = RECOVERY_DEADLINE_S
    throughput_floor: float = THROUGHPUT_FLOOR

    def validate(self) -> None:
        if self.upload_bandwidth_bps <= 0:
            raise ValidationError("upload bandwidth must be positive")
        if self.restore_bandwidth_bps <= 0:
            raise ValidationError("restore bandwidth must be positive")
        if self.metadata_memory_bytes <= 0:
            raise ValidationError("metadata memory budget must be positive")
        if self.max_concurrent_transfers <= 0:
            raise ValidationError("max concurrent transfers must be positive")
        if self.max_control_rps <= 0:
            raise ValidationError("control rate limit must be positive")
        if self.recovery_deadline_s <= 0:
            raise ValidationError("recovery deadline must be positive")
        if not 0.0 < self.throughput_floor <= 1.0:
            raise ValidationError("throughput floor must be in (0, 1]")


@dataclass(frozen=True)
class RecoveryTiming:
    """Deterministic phase latencies for the recovery capacity model."""

    detection_fence_s: float = 0.50
    scheduling_s: float = 0.30
    gang_setup_s: float = 2.00
    manifest_selection_s: float = 0.25
    integrity_verify_s: float = 0.40
    startup_s: float = 0.15

    def validate(self) -> None:
        for name, value in self.__dict__.items():
            if value < 0:
                raise ValidationError("recovery timing %s cannot be negative" % name)

    @property
    def fixed_seconds(self) -> float:
        return (
            self.detection_fence_s
            + self.scheduling_s
            + self.gang_setup_s
            + self.manifest_selection_s
            + self.integrity_verify_s
            + self.startup_s
        )


@dataclass(frozen=True)
class DrillConfig:
    """Configuration for the exact two-preemption checkpoint drill."""

    job_id: str = "accelerator-training-76345"
    seed: int = 20261209
    world_size: int = 8
    shard_size_bytes: int = 64 * 1024 * 1024
    initial_step: int = 10
    checkpoint_step: int = 12
    step_seconds: float = 0.10
    lease_ttl_s: float = 4.0
    heartbeat_at_s: float = 1.0
    partial_param_batch_count: int = 5
    checkpoint_start_at_s: float = 1.20
    first_preemption_at_s: float = 2.00
    late_upload_at_s: float = 5.30
    lease_expiry_at_s: float = 5.00
    second_gang_start_at_s: float = 5.10
    second_member_a_at_s: float = 5.40
    second_member_b_at_s: float = 5.80
    second_preemption_at_s: float = 6.00
    fence_at_s: float = 6.50
    stale_commit_at_s: float = 5.60
    measured_steps: int = 10
    warmup_multipliers: Tuple[float, ...] = (2.20, 1.60, 1.25)
    keep_committed_checkpoints: int = 2
    old_nodes: Tuple[str, ...] = ("old-node-0",)
    second_nodes: Tuple[str, ...] = ("new-node-a", "new-node-b")
    final_nodes: Tuple[str, ...] = ("recovery-node-a", "recovery-node-b")
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    timing: RecoveryTiming = field(default_factory=RecoveryTiming)

    def validate(self) -> None:
        if not self.job_id:
            raise ValidationError("job_id is required")
        if self.world_size < 2:
            raise ValidationError("world_size must be at least 2")
        if self.shard_size_bytes <= 0:
            raise ValidationError("shard size must be positive")
        if self.initial_step <= 0 or self.checkpoint_step <= self.initial_step:
            raise ValidationError("checkpoint step must be later than initial step")
        if self.step_seconds <= 0:
            raise ValidationError("step duration must be positive")
        if self.measured_steps <= 0:
            raise ValidationError("measured steps must be positive")
        if any(multiplier <= 0 for multiplier in self.warmup_multipliers):
            raise ValidationError("warmup multipliers must be positive")
        if self.partial_param_batch_count < 0 or self.partial_param_batch_count > self.world_size:
            raise ValidationError("partial param batch count is outside world size")
        for name in (
            "checkpoint_start_at_s",
            "first_preemption_at_s",
            "late_upload_at_s",
            "lease_expiry_at_s",
            "second_gang_start_at_s",
            "second_member_a_at_s",
            "second_member_b_at_s",
            "second_preemption_at_s",
            "fence_at_s",
            "stale_commit_at_s",
        ):
            if getattr(self, name) < 0:
                raise ValidationError("%s cannot be negative" % name)
        if self.fence_at_s < self.second_preemption_at_s:
            raise ValidationError("fence time must follow second preemption")
        if self.lease_expiry_at_s < self.first_preemption_at_s:
            raise ValidationError("lease expiry must follow first preemption")
        self.budget.validate()
        self.timing.validate()


@dataclass(frozen=True)
class ShardSpec:
    shard_id: str
    kind: ShardKind
    rank: int
    size_bytes: int

    def __post_init__(self) -> None:
        if not self.shard_id:
            raise ValidationError("shard_id is required")
        if not isinstance(self.kind, ShardKind):
            raise ValidationError("shard kind must be ShardKind")
        if self.rank < 0:
            raise ValidationError("shard rank cannot be negative")
        if self.size_bytes <= 0:
            raise ValidationError("shard size must be positive")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "kind": self.kind.value,
            "rank": self.rank,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class ShardArtifact:
    shard_id: str
    kind: ShardKind
    rank: int
    step: int
    version: str
    node_id: str
    run_epoch: int
    size_bytes: int
    digest: str
    object_key: str
    revision: int = 1
    uploaded_at: float = 0.0

    def metadata(self) -> Dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "kind": self.kind.value,
            "rank": self.rank,
            "step": self.step,
            "version": self.version,
            "node_id": self.node_id,
            "run_epoch": self.run_epoch,
            "size_bytes": self.size_bytes,
            "digest": self.digest,
            "object_key": self.object_key,
            "revision": self.revision,
            "uploaded_at": self.uploaded_at,
        }


@dataclass
class UploadSession:
    upload_id: str
    job_id: str
    target_step: int
    param_version: str
    optimizer_version: str
    run_epoch: int
    gang_generation: int
    owner_node: str
    required: Tuple[ShardSpec, ...]
    created_at: float
    status: UploadStatus = UploadStatus.UPLOADING
    shards: Dict[str, ShardArtifact] = field(default_factory=dict)
    bytes_uploaded: int = 0
    late_bytes: int = 0
    updated_at: float = 0.0
    fenced_at: Optional[float] = None
    committed_checkpoint_id: Optional[str] = None

    @property
    def required_by_id(self) -> Dict[str, ShardSpec]:
        return {spec.shard_id: spec for spec in self.required}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "upload_id": self.upload_id,
            "job_id": self.job_id,
            "target_step": self.target_step,
            "param_version": self.param_version,
            "optimizer_version": self.optimizer_version,
            "run_epoch": self.run_epoch,
            "gang_generation": self.gang_generation,
            "owner_node": self.owner_node,
            "required": [spec.to_dict() for spec in self.required],
            "status": self.status.value,
            "shards": [artifact.metadata() for artifact in sorted(self.shards.values(), key=lambda item: item.shard_id)],
            "bytes_uploaded": self.bytes_uploaded,
            "late_bytes": self.late_bytes,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "fenced_at": self.fenced_at,
            "committed_checkpoint_id": self.committed_checkpoint_id,
        }


@dataclass(frozen=True)
class CheckpointManifest:
    checkpoint_id: str
    job_id: str
    generation: int
    step: int
    param_version: str
    optimizer_version: str
    world_size: int
    shards: Tuple[Dict[str, Any], ...]
    manifest_digest: str
    committed_at: float
    run_epoch: int
    parent_checkpoint_id: Optional[str] = None

    def fingerprint_payload(self) -> Dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "job_id": self.job_id,
            "generation": self.generation,
            "step": self.step,
            "param_version": self.param_version,
            "optimizer_version": self.optimizer_version,
            "world_size": self.world_size,
            "shards": list(self.shards),
            "committed_at": self.committed_at,
            "run_epoch": self.run_epoch,
            "parent_checkpoint_id": self.parent_checkpoint_id,
        }

    def computed_digest(self) -> str:
        return fingerprint(self.fingerprint_payload())

    def metadata_bytes(self) -> int:
        return len(canonical_json(self.to_dict()).encode("utf-8")) + 128 * len(self.shards)

    @property
    def total_bytes(self) -> int:
        return int(sum(int(shard["size_bytes"]) for shard in self.shards))

    def to_dict(self) -> Dict[str, Any]:
        data = self.fingerprint_payload()
        data["manifest_digest"] = self.manifest_digest
        return data


@dataclass(frozen=True)
class LeaseToken:
    job_id: str
    node_id: str
    epoch: int
    run_id: str
    acquired_at: float
    expires_at: float

    def valid_at(self, now: float) -> bool:
        return now < self.expires_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "node_id": self.node_id,
            "epoch": self.epoch,
            "run_id": self.run_id,
            "acquired_at": self.acquired_at,
            "expires_at": self.expires_at,
        }


@dataclass(frozen=True)
class GangLease:
    job_id: str
    epoch: int
    run_id: str
    nodes: Tuple[str, ...]
    expires_at: float


@dataclass
class GangMember:
    node_id: str
    fence_epoch: int
    registered_at: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "fence_epoch": self.fence_epoch,
            "registered_at": self.registered_at,
        }


@dataclass
class Gang:
    gang_id: str
    job_id: str
    generation: int
    run_epoch: int
    run_id: str
    expected_nodes: Tuple[str, ...]
    created_at: float
    status: GangStatus = GangStatus.FORMING
    members: Dict[str, GangMember] = field(default_factory=dict)
    ready_at: Optional[float] = None
    aborted_at: Optional[float] = None
    reason: Optional[str] = None

    @property
    def all_registered(self) -> bool:
        return set(self.members) == set(self.expected_nodes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gang_id": self.gang_id,
            "job_id": self.job_id,
            "generation": self.generation,
            "run_epoch": self.run_epoch,
            "run_id": self.run_id,
            "expected_nodes": list(self.expected_nodes),
            "created_at": self.created_at,
            "status": self.status.value,
            "members": {node: member.to_dict() for node, member in sorted(self.members.items())},
            "ready_at": self.ready_at,
            "aborted_at": self.aborted_at,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RecoveryPhase:
    name: str
    seconds: float
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "seconds": round(self.seconds, 6), "detail": self.detail}


@dataclass
class RecoveryPlan:
    job_id: str
    now: float
    checkpoint_id: str
    checkpoint_generation: int
    checkpoint_step: int
    resume_step: int
    phases: List[RecoveryPhase]
    recovery_seconds: float
    restore_bytes: int
    restore_seconds: float
    metadata_bytes: int
    throughput_ratio: float
    meets_recovery_deadline: bool
    meets_throughput_floor: bool
    actions: List[str]
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.meets_recovery_deadline and self.meets_throughput_floor and not self.warnings

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "now": self.now,
            "checkpoint_id": self.checkpoint_id,
            "checkpoint_generation": self.checkpoint_generation,
            "checkpoint_step": self.checkpoint_step,
            "resume_step": self.resume_step,
            "phases": [phase.to_dict() for phase in self.phases],
            "recovery_seconds": round(self.recovery_seconds, 6),
            "recovery_deadline_s": 30.0,
            "restore_bytes": self.restore_bytes,
            "restore_seconds": round(self.restore_seconds, 6),
            "metadata_bytes": self.metadata_bytes,
            "throughput_ratio": round(self.throughput_ratio, 6),
            "throughput_floor": 0.70,
            "meets_recovery_deadline": self.meets_recovery_deadline,
            "meets_throughput_floor": self.meets_throughput_floor,
            "actions": list(self.actions),
            "warnings": list(self.warnings),
            "ok": self.ok,
        }


def build_shard_specs(world_size: int, shard_size_bytes: int) -> Tuple[ShardSpec, ...]:
    specs: List[ShardSpec] = []
    for rank in range(world_size):
        specs.append(
            ShardSpec("param-r%02d" % rank, ShardKind.PARAM, rank, shard_size_bytes)
        )
        specs.append(
            ShardSpec("optimizer-r%02d" % rank, ShardKind.OPTIMIZER, rank, shard_size_bytes)
        )
    return tuple(specs)


def total_shard_bytes(specs: Iterable[ShardSpec]) -> int:
    return sum(spec.size_bytes for spec in specs)
