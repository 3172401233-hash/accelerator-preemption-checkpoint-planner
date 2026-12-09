"""Atomic gang establishment state machine."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

from .fencing import LeaseAuthority
from .models import Gang, GangError, GangMember, GangStatus


class GangCoordinator:
    """Tracks at most one active gang per training job.

    A gang is only ``READY`` after every expected node has registered with the
    same fencing epoch.  A preemption during ``FORMING`` aborts the whole
    generation; partial registrations can never enter training.
    """

    def __init__(self, authority: Optional[LeaseAuthority] = None):
        self.authority = authority
        self.active_by_job: Dict[str, Gang] = {}
        self.gangs_by_id: Dict[str, Gang] = {}
        self.aborted_count = 0
        self.ready_count = 0

    def start(
        self,
        job_id: str,
        run_epoch: int,
        run_id: str,
        nodes: Sequence[str],
        now: float,
        generation: Optional[int] = None,
    ) -> Gang:
        nodes_tuple = tuple(nodes)
        if not nodes_tuple:
            raise GangError("gang requires at least one node")
        active = self.active_by_job.get(job_id)
        if active is not None and active.status in (GangStatus.FORMING, GangStatus.READY):
            raise GangError(
                "job %s already has active gang %s generation %d"
                % (job_id, active.gang_id, active.generation)
            )
        if generation is None:
            prior = [gang.generation for gang in self.gangs_by_id.values() if gang.job_id == job_id]
            generation = (max(prior) + 1) if prior else 1
        gang_id = "%s-gang-gen-%03d" % (job_id, generation)
        if gang_id in self.gangs_by_id:
            raise GangError("duplicate gang id %s" % gang_id)
        gang = Gang(
            gang_id=gang_id,
            job_id=job_id,
            generation=generation,
            run_epoch=run_epoch,
            run_id=run_id,
            expected_nodes=nodes_tuple,
            created_at=now,
        )
        self.gangs_by_id[gang_id] = gang
        self.active_by_job[job_id] = gang
        return gang

    def register_member(
        self,
        gang: Gang,
        node_id: str,
        now: float,
        authority: Optional[LeaseAuthority] = None,
        fence_epoch: Optional[int] = None,
    ) -> GangMember:
        if gang.status != GangStatus.FORMING:
            raise GangError("gang %s is %s" % (gang.gang_id, gang.status.value))
        if node_id not in gang.expected_nodes:
            raise GangError("node %s is not expected by gang %s" % (node_id, gang.gang_id))
        epoch = gang.run_epoch if fence_epoch is None else fence_epoch
        if authority is not None:
            authority.authorize_node(gang.job_id, node_id, epoch, now)
        if node_id in gang.members:
            return gang.members[node_id]
        member = GangMember(node_id=node_id, fence_epoch=epoch, registered_at=now)
        gang.members[node_id] = member
        return member

    def mark_ready(self, gang: Gang, now: float) -> Gang:
        if gang.status != GangStatus.FORMING:
            raise GangError("gang %s cannot become ready from %s" % (gang.gang_id, gang.status.value))
        missing = set(gang.expected_nodes) - set(gang.members)
        if missing:
            raise GangError("gang %s missing registrations: %s" % (gang.gang_id, ", ".join(sorted(missing))))
        if any(member.fence_epoch != gang.run_epoch for member in gang.members.values()):
            raise GangError("gang %s has mixed fencing epochs" % gang.gang_id)
        gang.status = GangStatus.READY
        gang.ready_at = now
        self.ready_count += 1
        return gang

    def abort(self, gang: Gang, now: float, reason: str) -> Gang:
        if gang.status == GangStatus.ABORTED:
            return gang
        gang.status = GangStatus.ABORTED
        gang.aborted_at = now
        gang.reason = reason
        self.aborted_count += 1
        if self.active_by_job.get(gang.job_id) is gang:
            del self.active_by_job[gang.job_id]
        return gang

    def guard_training(self, gang: Optional[Gang]) -> Gang:
        if gang is None:
            raise GangError("no active gang for training")
        if gang.status != GangStatus.READY:
            raise GangError("gang %s is not ready" % gang.gang_id)
        return gang

    def active_gang(self, job_id: str) -> Optional[Gang]:
        return self.active_by_job.get(job_id)

    def ready_gang_count(self, job_id: str) -> int:
        return sum(
            1
            for gang in self.gangs_by_id.values()
            if gang.job_id == job_id and gang.status == GangStatus.READY
        )
