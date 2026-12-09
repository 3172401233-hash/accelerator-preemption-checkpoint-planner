"""Recovery planning and mixed-generation checkpoint auditing."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .budget import transfer_seconds, throughput_ratio
from .checkpoint_store import CheckpointStore
from .models import (
    BudgetConfig,
    CheckpointManifest,
    RecoveryPhase,
    RecoveryPlan,
    RecoveryTiming,
    ShardKind,
)


class RecoveryPlanner:
    def __init__(self, store: CheckpointStore, budget: Optional[BudgetConfig] = None):
        self.store = store
        self.budget = budget or BudgetConfig()
        self.budget.validate()

    def plan(
        self,
        job_id: str,
        now: float,
        timing: Optional[RecoveryTiming] = None,
        warmup_multipliers: Sequence[float] = (2.20, 1.60, 1.25),
        measured_steps: int = 10,
        step_seconds: float = 0.10,
    ) -> RecoveryPlan:
        timing = timing or RecoveryTiming()
        timing.validate()
        manifest, source = self.store.select_recovery_checkpoint(job_id)
        violations = audit_manifest(manifest, self.store)
        if violations:
            raise ValueError("selected checkpoint failed audit: %s" % ", ".join(violations))

        shard_count = len(manifest.shards)
        restore_seconds = transfer_seconds(
            manifest.total_bytes,
            self.budget.restore_bandwidth_bps,
            shard_count=shard_count,
            max_concurrent=self.budget.max_concurrent_transfers,
            per_wave_setup_s=0.02,
        )
        metadata_bytes = manifest.metadata_bytes()
        if metadata_bytes > self.budget.metadata_memory_bytes:
            # The hot cache is bounded; the planner still reports the working
            # set so an operator can raise the fixed budget or stream metadata.
            metadata_warning = "manifest working set %d exceeds hot metadata budget %d" % (
                metadata_bytes,
                self.budget.metadata_memory_bytes,
            )
        else:
            metadata_warning = ""

        phases = [
            RecoveryPhase("detect-and-fence", timing.detection_fence_s, "detect preemption and advance fencing watermark"),
            RecoveryPhase("reschedule", timing.scheduling_s, "acquire new job lease and allocate replacement nodes"),
            RecoveryPhase("establish-gang", timing.gang_setup_s, "register all ranks/nodes and complete barrier"),
            RecoveryPhase("select-checkpoint", timing.manifest_selection_s, "choose newest complete generation and verify manifest"),
            RecoveryPhase("restore-shards", restore_seconds, "restore param and optimizer shards under bandwidth/concurrency budget"),
            RecoveryPhase("verify-checksums", timing.integrity_verify_s, "verify every shard digest and version binding"),
            RecoveryPhase("start-training", timing.startup_s, "rebuild optimizer state and admit first safe step"),
        ]
        recovery_seconds = sum(phase.seconds for phase in phases)
        ratio = throughput_ratio(step_seconds, warmup_multipliers, measured_steps)
        meets_deadline = recovery_seconds <= self.budget.recovery_deadline_s
        meets_throughput = ratio >= self.budget.throughput_floor
        actions = [
            "fence all run epochs older than the new scheduling incarnation",
            "select %s from %s" % (manifest.checkpoint_id, source),
            "restore %d matching param/optimizer shards" % shard_count,
            "verify step=%d param=%s optimizer=%s" % (
                manifest.step,
                manifest.param_version,
                manifest.optimizer_version,
            ),
            "establish one new gang generation before training",
            "resume at confirmed step %d" % (manifest.step + 1),
        ]
        warnings = [metadata_warning] if metadata_warning else []
        return RecoveryPlan(
            job_id=job_id,
            now=now,
            checkpoint_id=manifest.checkpoint_id,
            checkpoint_generation=manifest.generation,
            checkpoint_step=manifest.step,
            resume_step=manifest.step + 1,
            phases=phases,
            recovery_seconds=recovery_seconds,
            restore_bytes=manifest.total_bytes,
            restore_seconds=restore_seconds,
            metadata_bytes=metadata_bytes,
            throughput_ratio=ratio,
            meets_recovery_deadline=meets_deadline,
            meets_throughput_floor=meets_throughput,
            actions=actions,
            warnings=warnings,
        )


def audit_manifest(
    manifest: CheckpointManifest,
    store: Optional[CheckpointStore] = None,
) -> List[str]:
    """Return stable violation codes for a checkpoint generation."""
    violations: List[str] = []
    if manifest.computed_digest() != manifest.manifest_digest:
        violations.append("MANIFEST_DIGEST_MISMATCH")

    param_entries = [entry for entry in manifest.shards if entry.get("kind") == ShardKind.PARAM.value]
    optimizer_entries = [
        entry for entry in manifest.shards if entry.get("kind") == ShardKind.OPTIMIZER.value
    ]
    if len(param_entries) != manifest.world_size:
        violations.append("PARAM_SHARD_COUNT_INCOMPLETE")
    if len(optimizer_entries) != manifest.world_size:
        violations.append("OPTIMIZER_SHARD_COUNT_INCOMPLETE")

    seen_ids = set()
    for entry in manifest.shards:
        shard_id = str(entry.get("shard_id", ""))
        if not shard_id or shard_id in seen_ids:
            violations.append("DUPLICATE_OR_EMPTY_SHARD_ID")
        seen_ids.add(shard_id)

        kind = entry.get("kind")
        expected_version = (
            manifest.param_version if kind == ShardKind.PARAM.value else manifest.optimizer_version
        )
        if entry.get("step") != manifest.step:
            violations.append("SHARD_STEP_MISMATCH:%s" % shard_id)
        if entry.get("version") != expected_version:
            violations.append("VERSION_MIX:%s" % shard_id)
        if int(entry.get("checkpoint_generation", -1)) != manifest.generation:
            violations.append("CHECKPOINT_GENERATION_MIX:%s" % shard_id)
        if int(entry.get("run_epoch", -1)) <= 0:
            violations.append("MISSING_RUN_FENCE:%s" % shard_id)
        if store is not None:
            key = entry.get("object_key", "")
            payload = store._objects.get(key)
            if payload is None:
                violations.append("MISSING_SHARD_BYTES:%s" % shard_id)
            elif hashlib.sha256(payload).hexdigest() != entry.get("digest"):
                violations.append("SHARD_DIGEST_MISMATCH:%s" % shard_id)

    if store is not None and not store.verify_manifest(manifest):
        if "MANIFEST_DIGEST_MISMATCH" not in violations:
            violations.append("STORE_VERIFY_FAILED")
    return sorted(set(violations))


def mixed_generation_violation_summary(violations: Sequence[str]) -> Dict[str, int]:
    groups = {
        "incomplete": 0,
        "version_mix": 0,
        "generation_mix": 0,
        "digest": 0,
        "fence": 0,
        "other": 0,
    }
    for code in violations:
        if "COUNT_INCOMPLETE" in code:
            groups["incomplete"] += 1
        elif code.startswith("VERSION_MIX") or "STEP_MISMATCH" in code:
            groups["version_mix"] += 1
        elif code.startswith("CHECKPOINT_GENERATION_MIX"):
            groups["generation_mix"] += 1
        elif "DIGEST" in code or "VERIFY_FAILED" in code:
            groups["digest"] += 1
        elif "FENCE" in code:
            groups["fence"] += 1
        else:
            groups["other"] += 1
    return groups
