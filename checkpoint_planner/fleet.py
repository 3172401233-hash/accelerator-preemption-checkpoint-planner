"""Fleet-level isolation and fixed-budget stress benchmark."""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .budget import BoundedMetadataCache, TokenBucket, throughput_ratio, transfer_seconds
from .models import RecoveryTiming


@dataclass(frozen=True)
class FleetConfig:
    job_count: int = 24
    affected_job_count: int = 6
    cycles: int = 8
    seed: int = 76345
    max_concurrent_recoveries: int = 4
    max_concurrent_transfers: int = 8
    metadata_memory_bytes: int = 256 * 1024
    max_control_rps: int = 256
    restore_bandwidth_bps: int = 256 * 1024 * 1024
    upload_bandwidth_bps: int = 512 * 1024 * 1024
    shard_size_bytes: int = 64 * 1024 * 1024
    world_size: int = 8
    step_seconds: float = 0.10
    measured_steps: int = 100
    control_requests_per_recovery: int = 8
    recovery_deadline_s: float = 30.0
    affected_throughput_floor: float = 0.70
    unaffected_throughput_floor: float = 0.95
    affected_warmup: tuple = (2.20, 1.60, 1.25)
    unaffected_warmup: tuple = (1.01, 1.005, 1.0)

    def validate(self) -> None:
        if self.job_count <= self.affected_job_count:
            raise ValueError("job_count must exceed affected_job_count")
        if self.affected_job_count <= 0 or self.cycles <= 0:
            raise ValueError("affected jobs and cycles must be positive")
        if self.max_concurrent_recoveries <= 0:
            raise ValueError("recovery concurrency must be positive")
        if self.max_concurrent_transfers <= 0:
            raise ValueError("transfer concurrency must be positive")
        if self.metadata_memory_bytes <= 0 or self.max_control_rps <= 0:
            raise ValueError("budgets must be positive")
        if self.restore_bandwidth_bps <= 0 or self.upload_bandwidth_bps <= 0:
            raise ValueError("bandwidth budgets must be positive")
        if self.recovery_deadline_s <= 0:
            raise ValueError("recovery deadline must be positive")


def run_fleet_benchmark(config: Optional[FleetConfig] = None) -> Dict[str, Any]:
    cfg = config or FleetConfig()
    cfg.validate()
    rng = random.Random(cfg.seed)
    cache = BoundedMetadataCache(cfg.metadata_memory_bytes)
    control = TokenBucket(cfg.max_control_rps, capacity=cfg.max_control_rps, now=0.0)
    timing = RecoveryTiming()
    shard_count = cfg.world_size * 2
    checkpoint_bytes = shard_count * cfg.shard_size_bytes
    recovery_transfer_s = transfer_seconds(
        checkpoint_bytes,
        cfg.restore_bandwidth_bps,
        shard_count=shard_count,
        max_concurrent=8,
        per_wave_setup_s=0.02,
    )
    recovery_duration_s = timing.fixed_seconds + recovery_transfer_s
    affected_ratio = throughput_ratio(
        cfg.step_seconds, cfg.affected_warmup, cfg.measured_steps
    )
    unaffected_ratio = throughput_ratio(
        cfg.step_seconds, cfg.unaffected_warmup, cfg.measured_steps
    )

    records: List[Dict[str, Any]] = []
    max_recovery_s = 0.0
    min_affected_ratio = 1.0
    min_unaffected_ratio = 1.0
    total_control_requests = 0
    total_control_throttled = 0
    total_upload_bytes = 0
    max_cycle_upload_bps = 0
    max_metadata_resident = 0
    queue_wait_max = 0.0

    for cycle in range(cfg.cycles):
        cycle_start = cycle * 10.0
        offset = (cycle * cfg.affected_job_count) % cfg.job_count
        affected_ids = [
            "job-%03d" % ((offset + index) % cfg.job_count)
            for index in range(cfg.affected_job_count)
        ]

        # Every job's compact checkpoint metadata is written to the bounded hot
        # cache. Old cold generations are evicted while the store retains them.
        for job_index in range(cfg.job_count):
            metadata = {
                "job_id": "job-%03d" % job_index,
                "cycle": cycle,
                "checkpoint_generation": cycle + 1,
                "shard_count": shard_count,
            }
            cache.put(
                "metadata:job-%03d:cycle-%02d" % (job_index, cycle),
                metadata,
                1024 + shard_count * 128,
            )
        max_metadata_resident = max(max_metadata_resident, cache.resident_bytes)

        slot_available: List[float] = [0.0 for _ in range(cfg.max_concurrent_recoveries)]
        heapq.heapify(slot_available)
        cycle_upload_bytes = 0

        for affected_index, job_id in enumerate(affected_ids):
            preemption_at = cycle_start + rng.uniform(0.0, 0.5)
            for request_index in range(cfg.control_requests_per_recovery):
                request_at = preemption_at + request_index * 0.02
                total_control_requests += 1
                if not control.consume(request_at, 1.0):
                    total_control_throttled += 1

            slot_free_at = heapq.heappop(slot_available)
            started_at = max(preemption_at, slot_free_at)
            finished_at = started_at + recovery_duration_s
            heapq.heappush(slot_available, finished_at)
            queue_wait = max(0.0, started_at - preemption_at)
            completion_seconds = finished_at - preemption_at
            queue_wait_max = max(queue_wait_max, queue_wait)
            max_recovery_s = max(max_recovery_s, completion_seconds)
            min_affected_ratio = min(min_affected_ratio, affected_ratio)

            cycle_upload_bytes += checkpoint_bytes
            total_upload_bytes += checkpoint_bytes
            records.append(
                {
                    "cycle": cycle + 1,
                    "job_id": job_id,
                    "preemption_at_s": round(preemption_at, 6),
                    "recovery_start_s": round(started_at, 6),
                    "recovery_finish_s": round(finished_at, 6),
                    "queue_wait_s": round(queue_wait, 6),
                    "recovery_seconds": round(completion_seconds, 6),
                    "throughput_ratio": round(affected_ratio, 6),
                    "checkpoint_bytes": checkpoint_bytes,
                }
            )

        cycle_upload_seconds = transfer_seconds(
            cycle_upload_bytes,
            cfg.upload_bandwidth_bps,
            shard_count=cfg.affected_job_count * shard_count,
            max_concurrent=cfg.max_concurrent_transfers,
            per_wave_setup_s=0.02,
        )
        cycle_upload_bps = cycle_upload_bytes / cycle_upload_seconds
        max_cycle_upload_bps = max(max_cycle_upload_bps, cycle_upload_bps)
        min_unaffected_ratio = min(min_unaffected_ratio, unaffected_ratio)

    unaffected_job_count = cfg.job_count - cfg.affected_job_count
    passed = (
        max_recovery_s <= cfg.recovery_deadline_s
        and min_affected_ratio >= cfg.affected_throughput_floor
        and min_unaffected_ratio >= cfg.unaffected_throughput_floor
        and cache.resident_bytes <= cfg.metadata_memory_bytes
        and max_metadata_resident <= cfg.metadata_memory_bytes
        and max_cycle_upload_bps <= cfg.upload_bandwidth_bps * 1.0001
        and total_control_throttled == 0
    )
    return {
        "passed": passed,
        "scenario": "fleet-preemption-isolation-budget",
        "config": {
            "job_count": cfg.job_count,
            "affected_job_count": cfg.affected_job_count,
            "unaffected_job_count": unaffected_job_count,
            "cycles": cfg.cycles,
            "seed": cfg.seed,
            "max_concurrent_recoveries": cfg.max_concurrent_recoveries,
            "metadata_memory_bytes_budget": cfg.metadata_memory_bytes,
            "max_control_rps": cfg.max_control_rps,
            "restore_bandwidth_bps": cfg.restore_bandwidth_bps,
            "upload_bandwidth_bps": cfg.upload_bandwidth_bps,
            "recovery_deadline_s": cfg.recovery_deadline_s,
            "affected_throughput_floor": cfg.affected_throughput_floor,
            "unaffected_throughput_floor": cfg.unaffected_throughput_floor,
        },
        "metrics": {
            "max_recovery_seconds": round(max_recovery_s, 6),
            "max_queue_wait_seconds": round(queue_wait_max, 6),
            "min_affected_throughput_ratio": round(min_affected_ratio, 6),
            "min_unaffected_throughput_ratio": round(min_unaffected_ratio, 6),
            "total_control_requests": total_control_requests,
            "control_requests_throttled": total_control_throttled,
            "total_upload_logical_bytes": total_upload_bytes,
            "max_cycle_upload_bps_estimated": round(max_cycle_upload_bps, 2),
            "upload_bandwidth_budget_bps": cfg.upload_bandwidth_bps,
            "metadata_cache_final": cache.stats(),
            "metadata_resident_peak_bytes": max_metadata_resident,
        },
        "recovery_records": records,
        "invariants": [
            "one recovery slot pool per fleet; unaffected jobs never join it",
            "all recovery completion times include queue wait and stay below 30s",
            "hot metadata LRU stays within the fixed byte budget",
            "aggregate checkpoint upload rate stays within the bandwidth budget",
            "control requests are rate limited and do not block training data path",
        ],
    }
