"""Fixed budgets and deterministic resource accounting."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Dict, Tuple

from .models import BudgetError


class TokenBucket:
    """Deterministic token bucket for control-plane request rate limiting."""

    def __init__(self, rate_per_second: float, capacity: float = None, now: float = 0.0):
        if rate_per_second <= 0:
            raise BudgetError("rate must be positive")
        self.rate_per_second = float(rate_per_second)
        self.capacity = float(capacity if capacity is not None else rate_per_second)
        self.tokens = self.capacity
        self.last_at = float(now)
        self.rejected = 0

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self.last_at)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_second)
        self.last_at = now

    def consume(self, now: float, tokens: float = 1.0) -> bool:
        if tokens <= 0:
            return True
        self._refill(now)
        if self.tokens + 1e-12 >= tokens:
            self.tokens = max(0.0, self.tokens - tokens)
            return True
        self.rejected += 1
        return False

    def delay_for(self, now: float, tokens: float = 1.0) -> float:
        self._refill(now)
        if self.tokens >= tokens:
            return 0.0
        return max(0.0, (tokens - self.tokens) / self.rate_per_second)


class BoundedMetadataCache:
    """LRU metadata cache with a hard resident-byte budget.

    The authoritative manifests remain in the checkpoint store.  This cache
    only bounds hot metadata memory; cold entries are evicted and can be
    reloaded from persistent metadata.
    """

    def __init__(self, limit_bytes: int):
        if limit_bytes <= 0:
            raise BudgetError("metadata memory limit must be positive")
        self.limit_bytes = int(limit_bytes)
        self._entries: "OrderedDict[str, Tuple[Any, int]]" = OrderedDict()
        self.resident_bytes = 0
        self.evictions = 0
        self.put_count = 0
        self.hit_count = 0
        self.miss_count = 0

    def put(self, key: str, value: Any, size_bytes: int) -> None:
        size_bytes = int(size_bytes)
        if size_bytes <= 0:
            raise BudgetError("metadata entry size must be positive")
        if size_bytes > self.limit_bytes:
            raise BudgetError(
                "metadata entry %s is %d bytes above fixed budget %d"
                % (key, size_bytes, self.limit_bytes)
            )
        if key in self._entries:
            _, old_entry = self._entries.pop(key)
            old_size = old_entry[1]
            self.resident_bytes -= old_size
        self._entries[key] = (value, size_bytes)
        self.resident_bytes += size_bytes
        self._entries.move_to_end(key)
        self.put_count += 1
        while self.resident_bytes > self.limit_bytes and self._entries:
            _, evicted_entry = self._entries.popitem(last=False)
            evicted_size = evicted_entry[1]
            self.resident_bytes -= evicted_size
            self.evictions += 1

    def get(self, key: str, default: Any = None) -> Any:
        if key not in self._entries:
            self.miss_count += 1
            return default
        self.hit_count += 1
        value, _ = self._entries[key]
        self._entries.move_to_end(key)
        return value

    def __len__(self) -> int:
        return len(self._entries)

    def stats(self) -> Dict[str, int]:
        return {
            "entries": len(self._entries),
            "resident_bytes": self.resident_bytes,
            "limit_bytes": self.limit_bytes,
            "evictions": self.evictions,
            "put_count": self.put_count,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
        }


def transfer_seconds(
    total_bytes: int,
    bandwidth_bps: int,
    shard_count: int = 1,
    max_concurrent: int = 1,
    per_wave_setup_s: float = 0.0,
) -> float:
    """Estimate transfer time under an aggregate bandwidth and concurrency cap."""
    if total_bytes < 0:
        raise BudgetError("transfer bytes cannot be negative")
    if bandwidth_bps <= 0:
        raise BudgetError("bandwidth must be positive")
    if shard_count <= 0:
        raise BudgetError("shard count must be positive")
    if max_concurrent <= 0:
        raise BudgetError("concurrency must be positive")
    waves = int(math.ceil(shard_count / float(max_concurrent)))
    return total_bytes / float(bandwidth_bps) + waves * per_wave_setup_s


def throughput_ratio(
    step_seconds: float,
    warmup_multipliers: Sequence[float],
    measured_steps: int,
) -> float:
    """Return baseline-time / actual-time ratio for a warmup window."""
    if step_seconds <= 0:
        raise BudgetError("step duration must be positive")
    if measured_steps <= 0:
        raise BudgetError("measured steps must be positive")
    multipliers = list(warmup_multipliers)
    if any(value <= 0 for value in multipliers):
        raise BudgetError("warmup multipliers must be positive")
    baseline_seconds = measured_steps * step_seconds
    warmup_steps = min(len(multipliers), measured_steps)
    actual_seconds = sum(
        step_seconds * multipliers[index] for index in range(warmup_steps)
    )
    actual_seconds += max(0, measured_steps - warmup_steps) * step_seconds
    return baseline_seconds / actual_seconds
