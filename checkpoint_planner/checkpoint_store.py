"""In-memory object/checkpoint store with generation-aware commits.

The store models the safety-critical storage semantics without requiring a
real object store:

* each upload attempt has a unique session and staging namespace;
* shard bytes and metadata are immutable and checksum verified;
* a checkpoint manifest becomes current only after every required param and
  optimizer shard for one matching step/version is present;
* stale run epochs cannot commit a manifest;
* fenced/aborted staging data is reclaimed in bounded batches.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .models import (
    CheckpointIntegrityError,
    CheckpointManifest,
    CheckpointError,
    FenceError,
    IncompleteCheckpointError,
    ShardArtifact,
    ShardKind,
    ShardSpec,
    UploadSession,
    UploadStatus,
    canonical_json,
    fingerprint,
    sha256_hex,
)


class CheckpointStore:
    def __init__(self, keep_committed: int = 2):
        if keep_committed < 1:
            raise CheckpointError("keep_committed must be at least 1")
        self.keep_committed = keep_committed
        self._objects: Dict[str, bytes] = {}
        self.uploads: Dict[str, UploadSession] = {}
        self.manifests: Dict[str, CheckpointManifest] = {}
        self.current: Dict[str, str] = {}
        self.history: Dict[str, List[str]] = {}
        self.generation_seq: Dict[str, int] = {}
        self.committed_bytes = 0
        self.stale_commit_count = 0
        self.orphan_bytes_reclaimed = 0
        self.orphan_objects_reclaimed = 0

    @staticmethod
    def object_key(upload_id: str, shard_id: str) -> str:
        return "staging/%s/%s" % (upload_id, shard_id)

    def create_upload(
        self,
        *,
        upload_id: str,
        job_id: str,
        target_step: int,
        param_version: str,
        optimizer_version: str,
        run_epoch: int,
        gang_generation: int,
        owner_node: str,
        required: Sequence[ShardSpec],
        now: float,
    ) -> UploadSession:
        if not upload_id:
            raise CheckpointError("upload_id is required")
        if upload_id in self.uploads:
            raise CheckpointError("duplicate upload session: %s" % upload_id)
        required_tuple = tuple(required)
        shard_ids = [spec.shard_id for spec in required_tuple]
        if len(set(shard_ids)) != len(shard_ids):
            raise CheckpointError("duplicate required shard ids")
        if target_step <= 0:
            raise CheckpointError("target step must be positive")
        session = UploadSession(
            upload_id=upload_id,
            job_id=job_id,
            target_step=target_step,
            param_version=param_version,
            optimizer_version=optimizer_version,
            run_epoch=run_epoch,
            gang_generation=gang_generation,
            owner_node=owner_node,
            required=required_tuple,
            created_at=now,
            updated_at=now,
        )
        self.uploads[upload_id] = session
        return session

    def put_shard(
        self,
        upload_id: str,
        artifact: ShardArtifact,
        payload: bytes,
        now: float,
        authority: Optional[Any] = None,
    ) -> ShardArtifact:
        session = self._get_upload(upload_id)
        if session.status != UploadStatus.UPLOADING:
            raise CheckpointError(
                "upload %s is %s and cannot accept shards" % (upload_id, session.status.value)
            )
        if authority is not None:
            authority.authorize_node(
                session.job_id, artifact.node_id, artifact.run_epoch, now
            )
        return self._store_shard(session, artifact, payload, now, count_bytes=True)

    def land_async_batch(
        self,
        upload_id: str,
        items: Iterable[Tuple[ShardArtifact, bytes]],
        now: float,
    ) -> int:
        """Land a data-plane batch whose transfer completed asynchronously.

        This deliberately does not promote the batch to a checkpoint commit.
        The session remains fenced or incomplete, and commit still requires a
        current lease epoch plus the complete matching shard set.
        """
        session = self._get_upload(upload_id)
        if session.status != UploadStatus.UPLOADING:
            raise CheckpointError(
                "upload %s is %s and cannot land async batch"
                % (upload_id, session.status.value)
            )
        landed_bytes = 0
        for artifact, payload in items:
            stored = self._store_shard(session, artifact, payload, now, count_bytes=True)
            landed_bytes += stored.size_bytes
        session.late_bytes += landed_bytes
        session.updated_at = now
        return landed_bytes

    def commit_upload(
        self,
        upload_id: str,
        node_id: str,
        epoch: int,
        now: float,
        authority: Optional[Any] = None,
    ) -> CheckpointManifest:
        session = self._get_upload(upload_id)
        if authority is not None:
            try:
                authority.authorize_node(session.job_id, node_id, epoch, now)
            except FenceError:
                session.status = UploadStatus.FENCED
                session.fenced_at = now
                session.updated_at = now
                self.stale_commit_count += 1
                raise
            if epoch != session.run_epoch or node_id != session.owner_node:
                session.status = UploadStatus.FENCED
                session.fenced_at = now
                session.updated_at = now
                self.stale_commit_count += 1
                raise FenceError(
                    "commit token does not match upload %s owner=%s epoch=%s"
                    % (upload_id, session.owner_node, session.run_epoch)
                )

        if session.status == UploadStatus.FENCED:
            self.stale_commit_count += 1
            raise FenceError("upload %s was fenced" % upload_id)
        if session.status != UploadStatus.UPLOADING:
            raise CheckpointError("upload %s is %s" % (upload_id, session.status.value))

        missing = [spec.shard_id for spec in session.required if spec.shard_id not in session.shards]
        if missing:
            raise IncompleteCheckpointError(
                "checkpoint %s missing shards: %s" % (upload_id, ", ".join(missing))
            )

        entries: List[Dict[str, Any]] = []
        for spec in sorted(session.required, key=lambda item: (item.kind.value, item.rank)):
            artifact = session.shards[spec.shard_id]
            expected_version = (
                session.param_version
                if spec.kind == ShardKind.PARAM
                else session.optimizer_version
            )
            if artifact.kind != spec.kind or artifact.rank != spec.rank:
                raise CheckpointIntegrityError(
                    "shard identity mismatch for %s" % spec.shard_id
                )
            if artifact.step != session.target_step:
                raise CheckpointIntegrityError(
                    "shard %s step %d != checkpoint step %d"
                    % (spec.shard_id, artifact.step, session.target_step)
                )
            if artifact.version != expected_version:
                raise CheckpointIntegrityError(
                    "shard %s version %s does not match %s version %s"
                    % (spec.shard_id, artifact.version, spec.kind.value, expected_version)
                )
            key = self.object_key(upload_id, spec.shard_id)
            payload = self._objects.get(key)
            if payload is None:
                raise CheckpointIntegrityError("missing object bytes for %s" % key)
            if sha256_hex(payload) != artifact.digest:
                raise CheckpointIntegrityError("digest mismatch for %s" % spec.shard_id)
            entry = artifact.metadata()
            entry["object_key"] = key
            entry["checkpoint_generation"] = self.generation_seq.get(session.job_id, 0) + 1
            entries.append(entry)

        generation = self.generation_seq.get(session.job_id, 0) + 1
        self.generation_seq[session.job_id] = generation
        checkpoint_id = "ckpt-%s-step-%04d-gen-%03d" % (
            session.job_id,
            session.target_step,
            generation,
        )
        parent_id = self.current.get(session.job_id)
        manifest = CheckpointManifest(
            checkpoint_id=checkpoint_id,
            job_id=session.job_id,
            generation=generation,
            step=session.target_step,
            param_version=session.param_version,
            optimizer_version=session.optimizer_version,
            world_size=len([s for s in session.required if s.kind == ShardKind.PARAM]),
            shards=tuple(entries),
            manifest_digest="",
            committed_at=now,
            run_epoch=session.run_epoch,
            parent_checkpoint_id=parent_id,
        )
        manifest = CheckpointManifest(
            checkpoint_id=manifest.checkpoint_id,
            job_id=manifest.job_id,
            generation=manifest.generation,
            step=manifest.step,
            param_version=manifest.param_version,
            optimizer_version=manifest.optimizer_version,
            world_size=manifest.world_size,
            shards=manifest.shards,
            manifest_digest=manifest.computed_digest(),
            committed_at=manifest.committed_at,
            run_epoch=manifest.run_epoch,
            parent_checkpoint_id=manifest.parent_checkpoint_id,
        )

        # Logical atomic publication: metadata, current pointer and history
        # are updated together before the session is marked committed.
        self.manifests[checkpoint_id] = manifest
        self.current[session.job_id] = checkpoint_id
        self.history.setdefault(session.job_id, []).append(checkpoint_id)
        session.status = UploadStatus.COMMITTED
        session.committed_checkpoint_id = checkpoint_id
        session.updated_at = now
        self.committed_bytes += manifest.total_bytes
        self._retain_history(session.job_id)
        return manifest

    def abort_upload(self, upload_id: str, reason: str, now: float) -> UploadSession:
        session = self._get_upload(upload_id)
        if session.status == UploadStatus.UPLOADING:
            session.status = UploadStatus.ABORTED
            session.fenced_at = now
            session.updated_at = now
        session.abort_reason = reason  # type: ignore[attr-defined]
        return session

    def get_manifest(self, checkpoint_id: str) -> CheckpointManifest:
        try:
            return self.manifests[checkpoint_id]
        except KeyError:
            raise CheckpointError("unknown checkpoint: %s" % checkpoint_id)

    def get_current(self, job_id: str) -> CheckpointManifest:
        checkpoint_id = self.current.get(job_id)
        if checkpoint_id is None:
            raise CheckpointError("job %s has no current checkpoint" % job_id)
        return self.get_manifest(checkpoint_id)

    def verify_manifest(self, manifest: CheckpointManifest) -> bool:
        if manifest.computed_digest() != manifest.manifest_digest:
            return False
        for entry in manifest.shards:
            key = entry["object_key"]
            payload = self._objects.get(key)
            if payload is None or sha256_hex(payload) != entry["digest"]:
                return False
        return True

    def select_recovery_checkpoint(self, job_id: str) -> Tuple[CheckpointManifest, str]:
        current_id = self.current.get(job_id)
        if current_id is not None:
            manifest = self.manifests.get(current_id)
            if manifest is not None and self.verify_manifest(manifest):
                return manifest, "current-complete"
        for checkpoint_id in reversed(self.history.get(job_id, [])):
            manifest = self.manifests.get(checkpoint_id)
            if manifest is not None and self.verify_manifest(manifest):
                return manifest, "previous-complete"
        raise CheckpointError("job %s has no verifiable complete checkpoint" % job_id)

    def read_shard(self, manifest: CheckpointManifest, shard_id: str) -> bytes:
        for entry in manifest.shards:
            if entry["shard_id"] == shard_id:
                payload = self._objects.get(entry["object_key"])
                if payload is None:
                    raise CheckpointIntegrityError("missing %s" % entry["object_key"])
                return payload
        raise CheckpointError("shard %s not in checkpoint %s" % (shard_id, manifest.checkpoint_id))

    def gc_fenced_uploads(
        self,
        now: float,
        grace_seconds: float = 0.0,
        batch_limit: int = 128,
    ) -> Dict[str, int]:
        removed_sessions = 0
        removed_objects = 0
        removed_bytes = 0
        candidates = [
            session
            for session in self.uploads.values()
            if session.status in (UploadStatus.FENCED, UploadStatus.ABORTED)
            and now - (session.fenced_at or session.updated_at or session.created_at) >= grace_seconds
        ]
        candidates.sort(key=lambda item: item.updated_at)
        for session in candidates[: max(1, batch_limit)]:
            for shard_id in list(session.shards.keys()):
                key = self.object_key(session.upload_id, shard_id)
                artifact = session.shards[shard_id]
                if key in self._objects:
                    del self._objects[key]
                    removed_objects += 1
                    removed_bytes += artifact.size_bytes
            del self.uploads[session.upload_id]
            removed_sessions += 1
        self.orphan_bytes_reclaimed += removed_bytes
        self.orphan_objects_reclaimed += removed_objects
        return {
            "removed_sessions": removed_sessions,
            "removed_objects": removed_objects,
            "removed_bytes": removed_bytes,
            "remaining_uploads": len(self.uploads),
        }

    def resource_stats(self) -> Dict[str, int]:
        return {
            "objects": len(self._objects),
            "object_bytes": sum(len(payload) for payload in self._objects.values()),
            "uploads": len(self.uploads),
            "manifests": len(self.manifests),
            "current_jobs": len(self.current),
            "stale_commit_count": self.stale_commit_count,
            "orphan_bytes_reclaimed": self.orphan_bytes_reclaimed,
            "orphan_objects_reclaimed": self.orphan_objects_reclaimed,
            "committed_logical_bytes": self.committed_bytes,
        }

    def _get_upload(self, upload_id: str) -> UploadSession:
        try:
            return self.uploads[upload_id]
        except KeyError:
            raise CheckpointError("unknown upload session: %s" % upload_id)

    @staticmethod
    def _validate_artifact(
        session: UploadSession,
        spec: ShardSpec,
        artifact: ShardArtifact,
    ) -> None:
        if artifact.shard_id != spec.shard_id:
            raise CheckpointIntegrityError("shard id does not match spec")
        if artifact.kind != spec.kind or artifact.rank != spec.rank:
            raise CheckpointIntegrityError("shard identity does not match spec")
        if artifact.size_bytes != spec.size_bytes:
            raise CheckpointIntegrityError("shard size does not match spec")
        if artifact.step != session.target_step:
            raise CheckpointIntegrityError(
                "shard step %d != upload target %d" % (artifact.step, session.target_step)
            )
        expected_version = (
            session.param_version if spec.kind == ShardKind.PARAM else session.optimizer_version
        )
        if artifact.version != expected_version:
            raise CheckpointIntegrityError(
                "shard version %s != expected %s" % (artifact.version, expected_version)
            )
        if artifact.run_epoch != session.run_epoch:
            raise FenceError(
                "shard epoch %d does not match upload epoch %d"
                % (artifact.run_epoch, session.run_epoch)
            )
        if artifact.node_id != session.owner_node:
            raise FenceError(
                "shard node %s does not match upload owner %s"
                % (artifact.node_id, session.owner_node)
            )

    def _store_shard(
        self,
        session: UploadSession,
        artifact: ShardArtifact,
        payload: bytes,
        now: float,
        count_bytes: bool,
    ) -> ShardArtifact:
        spec = session.required_by_id[artifact.shard_id]
        self._validate_artifact(session, spec, artifact)
        actual_digest = sha256_hex(payload)
        if actual_digest != artifact.digest:
            raise CheckpointIntegrityError("payload digest mismatch for %s" % artifact.shard_id)
        key = self.object_key(session.upload_id, artifact.shard_id)
        existing = self._objects.get(key)
        if existing is not None:
            if existing != payload or session.shards[artifact.shard_id].digest != artifact.digest:
                raise CheckpointIntegrityError("immutable shard revision conflict for %s" % artifact.shard_id)
        else:
            self._objects[key] = payload
            if count_bytes:
                session.bytes_uploaded += artifact.size_bytes
        session.shards[artifact.shard_id] = artifact
        session.updated_at = now
        return artifact

    def _retain_history(self, job_id: str) -> None:
        checkpoint_ids = self.history.get(job_id, [])
        if len(checkpoint_ids) <= self.keep_committed:
            return
        obsolete = checkpoint_ids[: -self.keep_committed]
        for checkpoint_id in obsolete:
            manifest = self.manifests.pop(checkpoint_id, None)
            if manifest is None:
                continue
            for entry in manifest.shards:
                key = entry["object_key"]
                self._objects.pop(key, None)
            checkpoint_ids.remove(checkpoint_id)
