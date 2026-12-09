"""Deterministic end-to-end double-preemption recovery drill."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .budget import BoundedMetadataCache, TokenBucket, throughput_ratio, transfer_seconds
from .checkpoint_store import CheckpointStore
from .fencing import LeaseAuthority
from .gang import GangCoordinator
from .models import (
    CheckpointIntegrityError,
    BudgetConfig,
    DrillConfig,
    ShardArtifact,
    ShardKind,
    ShardSpec,
    build_shard_specs,
    deterministic_bytes,
    sha256_hex,
)
from .recovery import RecoveryPlanner, audit_manifest, mixed_generation_violation_summary

__all__ = ["run_double_preemption_drill", "run_drill_cycles", "make_synthetic_shard"]


def make_synthetic_shard(
    spec: ShardSpec,
    *,
    step: int,
    version: str,
    node_id: str,
    run_epoch: int,
    uploaded_at: float,
    upload_id: str,
    seed: int,
) -> Tuple[ShardArtifact, bytes]:
    """Create a small checksum-bearing model shard with a logical size."""
    payload_size = 64 if spec.size_bytes > 4096 else min(int(spec.size_bytes), 256)
    seed_text = "%d:%s:%s:%d:%s" % (
        seed,
        upload_id,
        spec.shard_id,
        step,
        version,
    )
    payload = deterministic_bytes(seed_text, payload_size)
    digest = sha256_hex(payload)
    artifact = ShardArtifact(
        shard_id=spec.shard_id,
        kind=spec.kind,
        rank=spec.rank,
        step=step,
        version=version,
        node_id=node_id,
        run_epoch=run_epoch,
        size_bytes=spec.size_bytes,
        digest=digest,
        object_key=CheckpointStore.object_key(upload_id, spec.shard_id),
        uploaded_at=uploaded_at,
    )
    return artifact, payload


def commit_checkpoint(
    store: CheckpointStore,
    config: DrillConfig,
    specs: Sequence[ShardSpec],
    *,
    upload_id: str,
    step: int,
    param_version: str,
    optimizer_version: str,
    run_epoch: int,
    node_id: str,
    now: float,
    authority: Optional[LeaseAuthority] = None,
    cache: Optional[BoundedMetadataCache] = None,
) -> Any:
    session = store.create_upload(
        upload_id=upload_id,
        job_id=config.job_id,
        target_step=step,
        param_version=param_version,
        optimizer_version=optimizer_version,
        run_epoch=run_epoch,
        gang_generation=1 if upload_id == "up-seed-010" else 3,
        owner_node=node_id,
        required=specs,
        now=now,
    )
    for index, spec in enumerate(sorted(specs, key=lambda item: (item.kind.value, item.rank))):
        version = param_version if spec.kind == ShardKind.PARAM else optimizer_version
        artifact, payload = make_synthetic_shard(
            spec,
            step=step,
            version=version,
            node_id=node_id,
            run_epoch=run_epoch,
            uploaded_at=now + index * 0.001,
            upload_id=upload_id,
            seed=config.seed,
        )
        store.put_shard(upload_id, artifact, payload, now + index * 0.001, authority)
    manifest = store.commit_upload(upload_id, node_id, run_epoch, now + len(specs) * 0.001, authority)
    if cache is not None:
        cache.put(
            "manifest:%s" % manifest.checkpoint_id,
            manifest.to_dict(),
            manifest.metadata_bytes(),
        )
    return manifest


def build_mixed_manifest_demo(
    store: CheckpointStore,
    config: DrillConfig,
    old_upload_id: str,
    seed_manifest: Any,
) -> Any:
    """Construct the unsafe mixed-generation manifest that the safe design rejects."""
    old_session = store.uploads[old_upload_id]
    entries: List[Dict[str, Any]] = []
    for artifact in sorted(old_session.shards.values(), key=lambda item: item.rank):
        entry = artifact.metadata()
        entry["step"] = config.checkpoint_step
        entry["version"] = "p%d" % config.checkpoint_step
        entry["checkpoint_generation"] = 2
        entries.append(entry)
    for entry in seed_manifest.shards:
        if entry["kind"] == ShardKind.OPTIMIZER.value:
            mixed_entry = dict(entry)
            mixed_entry["checkpoint_generation"] = seed_manifest.generation
            entries.append(mixed_entry)

    partial = type(seed_manifest)(
        checkpoint_id="unsafe-mixed-ckpt-step-%04d" % config.checkpoint_step,
        job_id=config.job_id,
        generation=2,
        step=config.checkpoint_step,
        param_version="p%d" % config.checkpoint_step,
        optimizer_version="o%d" % config.checkpoint_step,
        world_size=config.world_size,
        shards=tuple(entries),
        manifest_digest="",
        committed_at=config.late_upload_at_s,
        run_epoch=1,
        parent_checkpoint_id=seed_manifest.checkpoint_id,
    )
    return type(seed_manifest)(
        checkpoint_id=partial.checkpoint_id,
        job_id=partial.job_id,
        generation=partial.generation,
        step=partial.step,
        param_version=partial.param_version,
        optimizer_version=partial.optimizer_version,
        world_size=partial.world_size,
        shards=partial.shards,
        manifest_digest=partial.computed_digest(),
        committed_at=partial.committed_at,
        run_epoch=partial.run_epoch,
        parent_checkpoint_id=partial.parent_checkpoint_id,
    )


def run_double_preemption_drill(config: Optional[DrillConfig] = None) -> Dict[str, Any]:
    cfg = config or DrillConfig()
    cfg.validate()
    random.Random(cfg.seed)

    authority = LeaseAuthority()
    store = CheckpointStore(keep_committed=cfg.keep_committed_checkpoints)
    gangs = GangCoordinator(authority)
    cache = BoundedMetadataCache(cfg.budget.metadata_memory_bytes)
    control_limiter = TokenBucket(cfg.budget.max_control_rps, now=0.0)
    planner = RecoveryPlanner(store, cfg.budget)

    events: List[Dict[str, Any]] = []
    control_requests = 0
    control_throttled = 0

    def log(at: float, event_type: str, message: str, **details: Any) -> None:
        nonlocal control_requests, control_throttled
        allowed = control_limiter.consume(at)
        control_requests += 1
        if not allowed:
            control_throttled += 1
        event = {"t": round(float(at), 6), "type": event_type, "message": message}
        event.update(details)
        events.append(event)

    specs = build_shard_specs(cfg.world_size, cfg.shard_size_bytes)
    total_checkpoint_bytes = sum(spec.size_bytes for spec in specs)
    param_specs = [spec for spec in specs if spec.kind == ShardKind.PARAM]
    optimizer_specs = [spec for spec in specs if spec.kind == ShardKind.OPTIMIZER]

    # 1) Healthy initial incarnation and one complete recovery point at step 10.
    initial_lease = authority.acquire_gang(
        cfg.job_id, cfg.old_nodes, 0.0, cfg.lease_ttl_s, "run-A-initial"
    )
    gang_a = gangs.start(
        cfg.job_id, initial_lease.epoch, initial_lease.run_id, cfg.old_nodes, 0.0, generation=1
    )
    for node in cfg.old_nodes:
        gangs.register_member(gang_a, node, 0.0, authority, initial_lease.epoch)
    gangs.mark_ready(gang_a, 0.0)
    seed_manifest = commit_checkpoint(
        store,
        cfg,
        specs,
        upload_id="up-seed-step-%04d" % cfg.initial_step,
        step=cfg.initial_step,
        param_version="p%d" % cfg.initial_step,
        optimizer_version="o%d" % cfg.initial_step,
        run_epoch=initial_lease.epoch,
        node_id=cfg.old_nodes[0],
        now=0.0,
        authority=authority,
        cache=cache,
    )
    confirmed_steps = list(range(1, cfg.initial_step + 1))
    log(
        0.0,
        "complete_checkpoint_committed",
        "initial param+optimizer recovery point is current",
        checkpoint_id=seed_manifest.checkpoint_id,
        generation=seed_manifest.generation,
        step=seed_manifest.step,
        shards=len(seed_manifest.shards),
        logical_bytes=seed_manifest.total_bytes,
    )

    authority.renew_node(
        cfg.job_id, cfg.old_nodes[0], initial_lease.epoch, cfg.heartbeat_at_s, cfg.lease_ttl_s
    )
    log(cfg.heartbeat_at_s, "lease_renewed", "old node heartbeat extends lease")

    # 2) A new checkpoint starts for step 12. Only some param shards are staged;
    #    optimizer shards remain bound to the complete step-10 generation.
    old_upload_id = "up-old-partial-step-%04d" % cfg.checkpoint_step
    old_session = store.create_upload(
        upload_id=old_upload_id,
        job_id=cfg.job_id,
        target_step=cfg.checkpoint_step,
        param_version="p%d" % cfg.checkpoint_step,
        optimizer_version="o%d" % cfg.initial_step,
        run_epoch=initial_lease.epoch,
        gang_generation=gang_a.generation,
        owner_node=cfg.old_nodes[0],
        required=specs,
        now=cfg.checkpoint_start_at_s,
    )
    first_batch = param_specs[: cfg.partial_param_batch_count]
    for index, spec in enumerate(first_batch):
        at = cfg.checkpoint_start_at_s + 0.10 * index + 0.10
        artifact, payload = make_synthetic_shard(
            spec,
            step=cfg.checkpoint_step,
            version="p%d" % cfg.checkpoint_step,
            node_id=cfg.old_nodes[0],
            run_epoch=initial_lease.epoch,
            uploaded_at=at,
            upload_id=old_upload_id,
            seed=cfg.seed,
        )
        store.put_shard(old_upload_id, artifact, payload, at, authority)
    log(
        cfg.checkpoint_start_at_s + 0.6,
        "partial_checkpoint_write",
        "some new param shards are staged; optimizer still at previous step",
        upload_id=old_upload_id,
        param_shards_uploaded=len(first_batch),
        optimizer_shards_uploaded=0,
        bytes_uploaded=old_session.bytes_uploaded,
    )

    # 3) First preemption kills the old gang while the checkpoint is incomplete.
    gangs.abort(gang_a, cfg.first_preemption_at_s, "first accelerator preemption")
    log(
        cfg.first_preemption_at_s,
        "preemption_1",
        "old training gang is preempted during checkpoint write",
        gang_generation=gang_a.generation,
        run_epoch=initial_lease.epoch,
    )

    # 4) The old lease expires. An already-in-flight async batch finishes in the
    #    data plane after expiry, but it is only staging bytes.
    expired_leases = authority.sweep_expired(cfg.lease_expiry_at_s)
    log(
        cfg.lease_expiry_at_s,
        "lease_expired",
        "old node lease expired and its fencing token is no longer authoritative",
        expired_nodes=[token.node_id for token in expired_leases],
        epoch=initial_lease.epoch,
    )

    late_specs = param_specs[cfg.partial_param_batch_count :]
    late_items: List[Tuple[ShardArtifact, bytes]] = []
    for index, spec in enumerate(late_specs):
        artifact, payload = make_synthetic_shard(
            spec,
            step=cfg.checkpoint_step,
            version="p%d" % cfg.checkpoint_step,
            node_id=cfg.old_nodes[0],
            run_epoch=initial_lease.epoch,
            uploaded_at=cfg.late_upload_at_s + index * 0.01,
            upload_id=old_upload_id,
            seed=cfg.seed,
        )
        late_items.append((artifact, payload))
    late_bytes_landed = store.land_async_batch(old_upload_id, late_items, cfg.late_upload_at_s)
    log(
        cfg.late_upload_at_s,
        "async_upload_completed_after_lease_expiry",
        "old async batch lands in isolated staging namespace",
        upload_id=old_upload_id,
        shard_count=len(late_items),
        logical_bytes=late_bytes_landed,
        authoritative=False,
    )

    # 5) Rescheduling creates a second gang before the old attempt is committed.
    run_b = "run-B-second-gang"
    lease_b = authority.acquire_gang(
        cfg.job_id, cfg.second_nodes, cfg.second_gang_start_at_s, cfg.lease_ttl_s, run_b
    )
    gang_b = gangs.start(
        cfg.job_id, lease_b.epoch, run_b, cfg.second_nodes, cfg.second_gang_start_at_s, generation=2
    )
    gangs.register_member(
        gang_b, cfg.second_nodes[0], cfg.second_member_a_at_s, authority, lease_b.epoch
    )
    log(
        cfg.second_member_a_at_s,
        "gang_member_registered",
        "second gang member registered during establishment",
        gang_generation=gang_b.generation,
        node=cfg.second_nodes[0],
        epoch=lease_b.epoch,
    )
    gangs.register_member(
        gang_b, cfg.second_nodes[1], cfg.second_member_b_at_s, authority, lease_b.epoch
    )
    log(
        cfg.second_member_b_at_s,
        "gang_member_registered",
        "second gang has all registrations but has not completed barrier",
        gang_generation=gang_b.generation,
        node=cfg.second_nodes[1],
        epoch=lease_b.epoch,
    )

    # Old node tries to submit the batch/commit after lease expiry.
    stale_commit_error = ""
    try:
        store.commit_upload(
            old_upload_id, cfg.old_nodes[0], initial_lease.epoch, cfg.stale_commit_at_s, authority
        )
    except Exception as exc:  # expected fencing/incomplete rejection
        stale_commit_error = "%s: %s" % (type(exc).__name__, exc)
    log(
        cfg.stale_commit_at_s,
        "stale_commit_rejected",
        "old node result submission is fenced and cannot publish a checkpoint",
        upload_id=old_upload_id,
        old_epoch=initial_lease.epoch,
        current_epoch=authority.current_epoch(cfg.job_id),
        error=stale_commit_error,
        rejected=store.stale_commit_count > 0,
    )

    # 6) Second preemption strikes while gang B is still establishing.
    gangs.abort(gang_b, cfg.second_preemption_at_s, "second preemption during gang setup")
    log(
        cfg.second_preemption_at_s,
        "preemption_2",
        "second preemption aborts the incomplete new gang generation",
        gang_generation=gang_b.generation,
        run_epoch=lease_b.epoch,
        ready=False,
    )
    previous_epoch = authority.fence_job(
        cfg.job_id, cfg.fence_at_s, "second-preemption-fence"
    )
    log(
        cfg.fence_at_s,
        "generation_fenced",
        "all epochs through the aborted second gang are fenced",
        previous_epoch=previous_epoch,
        new_epoch=authority.current_epoch(cfg.job_id),
    )

    # 7) Safe recovery plan selects only the complete step-10 manifest.
    plan = planner.plan(
        cfg.job_id,
        cfg.fence_at_s,
        timing=cfg.timing,
        warmup_multipliers=cfg.warmup_multipliers,
        measured_steps=cfg.measured_steps,
        step_seconds=cfg.step_seconds,
    )
    phase_cursor = cfg.second_preemption_at_s
    phase_timeline: List[Dict[str, Any]] = []
    for phase in plan.phases:
        start = phase_cursor
        end = start + phase.seconds
        phase_timeline.append(
            {"name": phase.name, "start_s": round(start, 6), "end_s": round(end, 6), **phase.to_dict()}
        )
        phase_cursor = end
    resume_at = cfg.second_preemption_at_s + plan.recovery_seconds
    log(
        cfg.fence_at_s,
        "recovery_plan",
        "safe recovery uses the last complete param+optimizer generation",
        plan=plan.to_dict(),
        phase_timeline=phase_timeline,
        selected_checkpoint=plan.checkpoint_id,
        resume_step=plan.resume_step,
    )

    # The unsafe mixed manifest is audited and must be rejected by the same rules.
    mixed_manifest = build_mixed_manifest_demo(store, cfg, old_upload_id, seed_manifest)
    mixed_violations = audit_manifest(mixed_manifest, store)
    mixed_summary = mixed_generation_violation_summary(mixed_violations)
    log(
        cfg.fence_at_s + 0.01,
        "mixed_checkpoint_audit",
        "a hypothetical old/new shard mix is detected and never selected",
        violations=mixed_violations,
        summary=mixed_summary,
    )

    # 8) Final gang is established and the complete checkpoint is restored/verified.
    final_acquire_at = cfg.fence_at_s + cfg.timing.scheduling_s
    lease_c = authority.acquire_gang(
        cfg.job_id, cfg.final_nodes, final_acquire_at, max(30.0, cfg.budget.recovery_deadline_s), "run-C-recovery"
    )
    gang_c = gangs.start(
        cfg.job_id, lease_c.epoch, lease_c.run_id, cfg.final_nodes, final_acquire_at, generation=3
    )
    for index, node in enumerate(cfg.final_nodes):
        gangs.register_member(
            gang_c, node, final_acquire_at + 0.10 * (index + 1), authority, lease_c.epoch
        )
    gang_ready_at = final_acquire_at + cfg.timing.gang_setup_s
    gangs.mark_ready(gang_c, gang_ready_at)

    restored_shards = 0
    restored_bytes = 0
    for entry in seed_manifest.shards:
        payload = store.read_shard(seed_manifest, entry["shard_id"])
        if sha256_hex(payload) != entry["digest"]:
            raise CheckpointIntegrityError("restore verification failed for %s" % entry["shard_id"])
        restored_shards += 1
        restored_bytes += int(entry["size_bytes"])
    seed_audit = audit_manifest(seed_manifest, store)
    gangs.guard_training(gang_c)
    log(
        gang_ready_at,
        "gang_ready",
        "final gang is atomic and bound to one fencing epoch",
        gang_generation=gang_c.generation,
        epoch=lease_c.epoch,
        nodes=list(cfg.final_nodes),
    )
    log(
        resume_at,
        "training_resumed",
        "training resumes from step %d with matching parameter and optimizer state"
        % plan.resume_step,
        resume_step=plan.resume_step,
        restored_shards=restored_shards,
        restored_bytes=restored_bytes,
        recovery_seconds_from_second_preemption=round(plan.recovery_seconds, 6),
    )

    # Throughput warmup window after recovery.
    step_durations = []
    for index in range(cfg.measured_steps):
        multiplier = cfg.warmup_multipliers[index] if index < len(cfg.warmup_multipliers) else 1.0
        duration = cfg.step_seconds * multiplier
        step_durations.append(round(duration, 6))
    throughput_ratio_value = throughput_ratio(
        cfg.step_seconds, cfg.warmup_multipliers, cfg.measured_steps
    )

    # 9) Training advances through steps 11 and 12 and publishes a new complete
    #    checkpoint generation. The stale partial attempt remains orphaned.
    final_checkpoint_at = resume_at + 0.20
    final_manifest = commit_checkpoint(
        store,
        cfg,
        specs,
        upload_id="up-final-step-%04d" % cfg.checkpoint_step,
        step=cfg.checkpoint_step,
        param_version="p%d" % cfg.checkpoint_step,
        optimizer_version="o%d" % cfg.checkpoint_step,
        run_epoch=lease_c.epoch,
        node_id=cfg.final_nodes[0],
        now=final_checkpoint_at,
        authority=authority,
        cache=cache,
    )
    confirmed_steps.extend([cfg.initial_step + 1, cfg.checkpoint_step])
    final_audit = audit_manifest(final_manifest, store)
    upload_estimate_seconds = transfer_seconds(
        total_checkpoint_bytes,
        cfg.budget.upload_bandwidth_bps,
        shard_count=len(specs),
        max_concurrent=cfg.budget.max_concurrent_transfers,
        per_wave_setup_s=0.02,
    )
    log(
        final_checkpoint_at + upload_estimate_seconds,
        "new_complete_checkpoint_committed",
        "new complete generation continues lineage instead of restarting from zero",
        checkpoint_id=final_manifest.checkpoint_id,
        generation=final_manifest.generation,
        step=final_manifest.step,
        parent=final_manifest.parent_checkpoint_id,
        upload_estimate_seconds=round(upload_estimate_seconds, 6),
        bandwidth_budget_bps=cfg.budget.upload_bandwidth_bps,
    )

    # 10) Bounded GC reclaims only fenced/aborted staging data after the drill.
    gc_stats = store.gc_fenced_uploads(now=final_checkpoint_at + 30.0, grace_seconds=0.0, batch_limit=64)
    log(
        final_checkpoint_at + 30.0,
        "orphan_gc",
        "stale staged bytes are reclaimed in a bounded batch",
        **gc_stats,
    )

    current_manifest = store.get_current(cfg.job_id)
    committed_ids = list(store.history.get(cfg.job_id, []))
    events.sort(key=lambda event: event["t"])
    active_ready_gangs = [
        gang.to_dict() for gang in gangs.gangs_by_id.values()
        if gang.job_id == cfg.job_id and gang.status.value == "ready"
    ]
    cache_stats = cache.stats()

    expected_confirmed = list(range(1, cfg.checkpoint_step + 1))
    duplicate_steps = len(confirmed_steps) != len(set(confirmed_steps))
    lost_steps = [step for step in expected_confirmed if step not in set(confirmed_steps)]
    safety_violations: List[str] = []
    if current_manifest.checkpoint_id != final_manifest.checkpoint_id:
        safety_violations.append("CURRENT_POINTER_NOT_FINAL_CHECKPOINT")
    if current_manifest.generation != 2:
        safety_violations.append("UNEXPECTED_CURRENT_GENERATION")
    if seed_audit:
        safety_violations.extend("SEED:%s" % code for code in seed_audit)
    if final_audit:
        safety_violations.extend("FINAL:%s" % code for code in final_audit)
    if not mixed_violations:
        safety_violations.append("MIXED_CHECKPOINT_NOT_DETECTED")
    if not any(code.startswith("VERSION_MIX") or code.startswith("SHARD_STEP_MISMATCH") for code in mixed_violations):
        safety_violations.append("MIXED_VERSION_NOT_REPORTED")
    if store.stale_commit_count < 1 or authority.stale_rejections < 1:
        safety_violations.append("STALE_COMMIT_NOT_FENCED")
    if duplicate_steps:
        safety_violations.append("DUPLICATE_CONFIRMED_STEP")
    if lost_steps:
        safety_violations.append("LOST_CONFIRMED_STEP:%s" % ",".join(map(str, lost_steps)))
    if len(active_ready_gangs) != 1:
        safety_violations.append("EXPECTED_ONE_READY_GANG")
    if cache_stats["resident_bytes"] > cfg.budget.metadata_memory_bytes:
        safety_violations.append("METADATA_MEMORY_BUDGET_EXCEEDED")
    if plan.recovery_seconds > cfg.budget.recovery_deadline_s:
        safety_violations.append("RECOVERY_DEADLINE_EXCEEDED")
    if throughput_ratio_value < cfg.budget.throughput_floor:
        safety_violations.append("THROUGHPUT_FLOOR_VIOLATED")
    if gc_stats["removed_sessions"] < 1:
        safety_violations.append("STALE_UPLOAD_NOT_GC")

    metrics = {
        "preemption_count": 2,
        "recovery_seconds": round(plan.recovery_seconds, 6),
        "recovery_deadline_s": cfg.budget.recovery_deadline_s,
        "within_recovery_deadline": plan.meets_recovery_deadline,
        "throughput_ratio": round(throughput_ratio_value, 6),
        "throughput_floor": cfg.budget.throughput_floor,
        "within_throughput_floor": plan.meets_throughput_floor,
        "measured_step_durations_s": step_durations,
        "confirmed_steps": confirmed_steps,
        "confirmed_step_count": len(confirmed_steps),
        "duplicate_confirmed_steps": len(confirmed_steps) - len(set(confirmed_steps)),
        "lost_confirmed_steps": lost_steps,
        "mixed_checkpoint_recoveries": 0,
        "mixed_audit_violations": mixed_violations,
        "mixed_audit_summary": mixed_summary,
        "stale_commit_rejected": store.stale_commit_count,
        "stale_lease_authority_rejections": authority.stale_rejections,
        "control_requests": control_requests,
        "control_requests_throttled": control_throttled,
        "control_rate_budget_rps": cfg.budget.max_control_rps,
        "late_async_bytes_landed_non_authoritative": late_bytes_landed,
        "restore_shards": restored_shards,
        "restore_bytes": restored_bytes,
        "restore_bandwidth_bps": cfg.budget.restore_bandwidth_bps,
        "upload_bandwidth_bps_budget": cfg.budget.upload_bandwidth_bps,
        "upload_estimate_seconds": round(upload_estimate_seconds, 6),
        "metadata_cache": cache_stats,
        "metadata_memory_budget_bytes": cfg.budget.metadata_memory_bytes,
        "gc": gc_stats,
        "store": store.resource_stats(),
        "active_ready_gang_count": len(active_ready_gangs),
        "active_run_epoch": lease_c.epoch,
        "active_gang_generation": gang_c.generation,
        "current_checkpoint_id": current_manifest.checkpoint_id,
        "current_checkpoint_generation": current_manifest.generation,
        "current_checkpoint_step": current_manifest.step,
        "committed_checkpoint_ids": committed_ids,
        "aborted_gang_generations": [gang_b.generation],
    }

    return {
        "ok": not safety_violations,
        "scenario": "double-preemption-checkpoint-recovery",
        "planner": "accelerator-preemption-checkpoint-planner",
        "config": _config_to_dict(cfg),
        "events": events,
        "recovery_plan": plan.to_dict(),
        "phase_timeline": phase_timeline,
        "seed_checkpoint": seed_manifest.to_dict(),
        "final_checkpoint": final_manifest.to_dict(),
        "active_gangs": [gang_c.to_dict()],
        "all_gangs": [gang.to_dict() for gang in gangs.gangs_by_id.values()],
        "metrics": metrics,
        "safety_violations": safety_violations,
    }


def run_drill_cycles(cycles: int = 8, seed_base: int = 20261209) -> Dict[str, Any]:
    if cycles <= 0:
        raise ValueError("cycles must be positive")
    cycle_reports: List[Dict[str, Any]] = []
    max_recovery = 0.0
    min_throughput = 1.0
    all_ok = True
    total_stale = 0
    for cycle in range(cycles):
        config = DrillConfig(seed=seed_base + cycle)
        report = run_double_preemption_drill(config)
        cycle_reports.append(
            {
                "cycle": cycle + 1,
                "seed": config.seed,
                "ok": report["ok"],
                "recovery_seconds": report["metrics"]["recovery_seconds"],
                "throughput_ratio": report["metrics"]["throughput_ratio"],
                "stale_commit_rejected": report["metrics"]["stale_commit_rejected"],
                "safety_violations": report["safety_violations"],
            }
        )
        all_ok = all_ok and report["ok"]
        max_recovery = max(max_recovery, report["metrics"]["recovery_seconds"])
        min_throughput = min(min_throughput, report["metrics"]["throughput_ratio"])
        total_stale += report["metrics"]["stale_commit_rejected"]
    passed = (
        all_ok
        and max_recovery <= DrillConfig().budget.recovery_deadline_s
        and min_throughput >= DrillConfig().budget.throughput_floor
        and total_stale >= cycles
    )
    return {
        "passed": passed,
        "cycles": cycles,
        "seed_base": seed_base,
        "max_recovery_seconds": round(max_recovery, 6),
        "recovery_deadline_s": 30.0,
        "min_throughput_ratio": round(min_throughput, 6),
        "throughput_floor": 0.70,
        "total_stale_commits_rejected": total_stale,
        "cycle_reports": cycle_reports,
    }


def _config_to_dict(config: DrillConfig) -> Dict[str, Any]:
    data = dict(config.__dict__)
    data["warmup_multipliers"] = list(config.warmup_multipliers)
    data["old_nodes"] = list(config.old_nodes)
    data["second_nodes"] = list(config.second_nodes)
    data["final_nodes"] = list(config.final_nodes)
    data["budget"] = config.budget.__dict__
    data["timing"] = config.timing.__dict__
    return data
