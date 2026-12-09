"""Lease and fencing-token authority for one training job."""

from __future__ import annotations

from typing import Dict, List, Optional

from .models import FenceError, GangLease, LeaseToken


class LeaseAuthority:
    """Linearizable-in-the-model owner/fence authority.

    Every checkpoint commit, shard submission and gang registration carries
    ``(node_id, epoch)``.  A stale epoch or expired node lease is rejected.
    A new scheduling incarnation always receives a larger epoch.
    """

    def __init__(self) -> None:
        self._epoch_seq: Dict[str, int] = {}
        self._node_leases: Dict[str, Dict[str, LeaseToken]] = {}
        self.stale_rejections = 0
        self.fence_events: List[Dict[str, object]] = []

    def current_epoch(self, job_id: str) -> int:
        return self._epoch_seq.get(job_id, 0)

    def acquire_gang(
        self,
        job_id: str,
        nodes: List[str] | tuple,
        now: float,
        ttl_seconds: float,
        run_id: str,
    ) -> GangLease:
        if ttl_seconds <= 0:
            raise FenceError("lease TTL must be positive")
        nodes_tuple = tuple(nodes)
        if not nodes_tuple or len(set(nodes_tuple)) != len(nodes_tuple):
            raise FenceError("gang nodes must be non-empty and unique")
        epoch = self._epoch_seq.get(job_id, 0) + 1
        self._epoch_seq[job_id] = epoch
        leases = {
            node_id: LeaseToken(
                job_id=job_id,
                node_id=node_id,
                epoch=epoch,
                run_id=run_id,
                acquired_at=now,
                expires_at=now + ttl_seconds,
            )
            for node_id in nodes_tuple
        }
        self._node_leases[job_id] = leases
        return GangLease(
            job_id=job_id,
            epoch=epoch,
            run_id=run_id,
            nodes=nodes_tuple,
            expires_at=now + ttl_seconds,
        )

    def authorize_node(
        self,
        job_id: str,
        node_id: str,
        epoch: int,
        now: float,
    ) -> LeaseToken:
        leases = self._node_leases.get(job_id, {})
        token = leases.get(node_id)
        if token is None or token.epoch != epoch:
            self.stale_rejections += 1
            raise FenceError(
                "stale fencing token for job=%s node=%s epoch=%s at t=%.3f"
                % (job_id, node_id, epoch, now)
            )
        if not token.valid_at(now):
            self.stale_rejections += 1
            raise FenceError(
                "lease expired for job=%s node=%s epoch=%s at t=%.3f"
                % (job_id, node_id, epoch, now)
            )
        return token

    def renew_node(
        self,
        job_id: str,
        node_id: str,
        epoch: int,
        now: float,
        ttl_seconds: float,
    ) -> LeaseToken:
        token = self.authorize_node(job_id, node_id, epoch, now)
        renewed = LeaseToken(
            job_id=token.job_id,
            node_id=token.node_id,
            epoch=token.epoch,
            run_id=token.run_id,
            acquired_at=token.acquired_at,
            expires_at=now + ttl_seconds,
        )
        self._node_leases[job_id][node_id] = renewed
        return renewed

    def expire_node(self, job_id: str, node_id: str, now: float) -> Optional[LeaseToken]:
        leases = self._node_leases.get(job_id, {})
        token = leases.get(node_id)
        if token is None:
            return None
        if token.valid_at(now):
            return None
        del leases[node_id]
        return token

    def sweep_expired(self, now: float) -> List[LeaseToken]:
        expired: List[LeaseToken] = []
        for job_id, leases in list(self._node_leases.items()):
            for node_id, token in list(leases.items()):
                if not token.valid_at(now):
                    del leases[node_id]
                    expired.append(token)
        return expired

    def fence_job(self, job_id: str, now: float, reason: str) -> int:
        """Advance the fencing watermark and clear all current node leases."""
        previous_epoch = self._epoch_seq.get(job_id, 0)
        new_epoch = previous_epoch + 1
        self._epoch_seq[job_id] = new_epoch
        self._node_leases.pop(job_id, None)
        self.fence_events.append(
            {
                "at": now,
                "job_id": job_id,
                "previous_epoch": previous_epoch,
                "new_epoch": new_epoch,
                "reason": reason,
            }
        )
        return previous_epoch

    def active_nodes(self, job_id: str, now: float) -> List[str]:
        leases = self._node_leases.get(job_id, {})
        return [node_id for node_id, token in leases.items() if token.valid_at(now)]

    def snapshot(self, job_id: str, now: float) -> List[Dict[str, object]]:
        return [
            token.to_dict()
            for token in self._node_leases.get(job_id, {}).values()
            if token.valid_at(now)
        ]
